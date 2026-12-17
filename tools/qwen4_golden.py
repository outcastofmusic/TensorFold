"""Qwen4-35B-A3B on the fork against transformers' Qwen4 decoder, teacher-forced (playbook 4.5-4.7; PLAN W0/W1).

    python tools/qwen4_golden.py reference MODEL REF.npz [--long] [--fp32] [--layers 0,3,39]   # CPU
    python tools/qwen4_golden.py ids MODEL IDS.npz [--long]           # anywhere: the prompts' ids alone
    python tools/qwen4_golden.py engine MODEL REF.npz OUT.npz [--layers 0,3,39] [--kv int8]  # GPU (W1)
    python tools/qwen4_golden.py compare REF.npz OUT.npz              # anywhere: numpy only

``reference`` renders three prompts (chat, a tool call, code; ``--long`` adds a document of about 3,000 tokens that
takes the indexed layers past 2,048 keys) through the checkpoint's template, then runs each through transformers'
``Qwen4ExpTextDecoderLayer`` one layer at a time on the CPU. Each layer is built when it runs and freed after, from
the checkpoint's tensors decoded to bf16 (NVFP4 experts, FP8 1x64 or 128x128 blocks, BF16). The n-gram rows are read
from the table's shards on demand, so the 20 GB table is never built. It saves the ids, the residual streams after
layer 0 and after the last layer ([T, streams x hidden]), and each row's top-20 logits with the row's logsumexp.

``engine`` replays REF's ids through the fork's weights in 16-row decode windows: once with layer 0 alone, for its
streams, then whole, for the last streams and the logits. ``compare`` reports, per prompt, the streams' relative
error (layer 0 and last) and top-1 agreement. It also reports KL(reference || engine) over the reference's top 20,
with each side's log-probabilities exact through its logsumexp.

``--fp32`` runs the reference with float32 weights and activations (the same decoded values, no bf16 rounding of
either): the yardstick for how far a bf16 forward, transformers' or the engine's, drifts on its own. ``--layers``
also keeps the streams after each listed layer (``{name}.L{i}``), on both sides, so ``compare`` shows where two
forwards part.

``ids`` saves the rendered prompts' ids alone, for engine-against-engine comparisons where no reference is needed
(a run against itself, int8 KV against bf16, another checkpoint such as Flash Next's). ``engine --kv`` picks the KV
cache dtype (bf16 by default; the server's default is int8).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOP = 20
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                           "parameters": {"type": "object", "properties": {
                                               "city": {"type": "string"}, "unit": {"type": "string",
                                                                                    "enum": ["c", "f"]}},
                                               "required": ["city"]}}}]


def prompts(long: bool) -> dict[str, tuple[list[dict], list | None]]:
    out = {
        "chat": ([{"role": "user", "content": "Explain in three sentences why the sky is blue."}], None),
        "tool": ([{"role": "user", "content": "What's the weather in Thessaloniki right now, in celsius?"}], TOOLS),
        "code": ([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number "
                                              "iteratively, with a docstring."}], None),
    }
    if long:
        root = Path(__file__).resolve().parents[1]
        doc = "\n\n".join(p.read_text() for p in sorted((root / "docs").rglob("*.md"))[:8])[:13000]
        out["long"] = ([{"role": "user", "content": doc + "\n\nIn two sentences, what are these documents about?"}],
                       None)
    return out


# --- the checkpoint as transformers' tensors ---

class Checkpoint:
    """Tensors by name through the index, decoded to float: NVFP4 triples, FP8 blocks, BF16."""

    def __init__(self, model: Path) -> None:
        self.dir = model
        self.where = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        self.files: dict = {}

    def raw(self, name: str):
        from safetensors import safe_open

        file = self.where[name]
        if file not in self.files:
            self.files[file] = safe_open(str(self.dir / file), framework="pt")
        return self.files[file].get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self.where

    def weight(self, base: str):
        """``base``.weight as float32 (an NVFP4 triple, block FP8 by its scale's shape, MXFP8, or plain)."""

        import torch

        from tensorfold.cuda.nvfp4.format import dequant

        w = self.raw(base + ".weight")
        if w.dtype == torch.uint8 and self.has(base + ".weight_scale_2"):
            s, s2 = self.raw(base + ".weight_scale"), float(self.raw(base + ".weight_scale_2").float().reshape(-1)[0])
            return torch.from_numpy(dequant("nvfp4", w.numpy(), s.view(torch.uint8).numpy(), s2))
        if w.dtype == torch.float8_e4m3fn and self.has(base + ".weight_scale_inv"):
            s = self.raw(base + ".weight_scale_inv").float()
            n, k = w.shape
            rows = 1 if s.shape[0] == n else 128                       # 1x64 (our requant) or 128x128 blocks
            full = s.repeat_interleave(rows, 0)[:n].repeat_interleave(k // s.shape[1], 1)
            return w.float() * full
        if w.dtype == torch.float8_e4m3fn and self.has(base + ".weight_scale"):
            s = self.raw(base + ".weight_scale")
            if s.dtype == torch.uint8:                                 # MXFP8: an e8m0 exponent per 32 inputs
                # by 8,192 rows: dequant's int32 and float32 temporaries over the whole 248,320-row head passed
                # the 16 GB container (exit 137)
                wb, sb, out = w.view(torch.uint8).numpy(), s.numpy(), torch.empty(w.shape)
                for r in range(0, w.shape[0], 8192):
                    out[r:r + 8192] = torch.from_numpy(dequant("mxfp8", wb[r:r + 8192], sb[r:r + 8192]))
                return out
            return w.float() * s.float().reshape(-1)[0]
        return w.float()


class ShardRows:
    """``nn.Embedding``'s face over the n-gram table's shards (FP8 with one scale, BF16, or NVFP4: packed pairs with
    each shard's e4m3 scale per 16 values and the table's one ``weight_scale_2``, as local-inference-lab's QAD
    checkpoint stores them), read row by row."""

    def __init__(self, ck: Checkpoint, base: str, dtype=None) -> None:
        import torch

        self.ck, self.base, self.dtype = ck, base, dtype or torch.bfloat16
        self.shards = sorted((n for n in ck.where if n.startswith(base + ".shard_") and n.endswith(".weight")),
                             key=lambda n: int(n[len(base) + 7:-len(".weight")]))
        self.per = ck.raw(self.shards[0]).shape[0]
        self.nvfp4 = ck.raw(self.shards[0]).dtype == torch.uint8
        scale = base + (".weight_scale_2" if self.nvfp4 else ".weight_scale")
        self.scale = float(ck.raw(scale).float().reshape(-1)[0]) if ck.has(scale) else 1.0
        self.weight = torch.empty(0)                                   # transformers reads its device

    def __call__(self, ids):
        import torch

        flat = ids.reshape(-1).tolist()
        rows = {}
        for i in set(flat):
            shard, row = self.shards[i // self.per], i % self.per
            t = self.ck.raw(shard)[row]
            if self.nvfp4:
                from tensorfold.cuda.nvfp4.format import dequant

                s = self.ck.raw(shard.removesuffix(".weight") + ".weight_scale")[row]
                t = torch.from_numpy(dequant("nvfp4", t.view(1, -1).numpy(), s.view(torch.uint8).view(1, -1).numpy(),
                                             self.scale)).view(-1)
                rows[i] = t.to(self.dtype)
                continue
            rows[i] = (t.float() * self.scale).to(self.dtype)
        return torch.stack([rows[i] for i in flat]).view(*ids.shape, -1)


def _text_config(model: Path):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    text = dict(json.loads((model / "config.json").read_text())["text_config"])
    text.pop("model_type", None)
    text.pop("mtp", None)
    cfg = Qwen4ExpTextConfig(**text)
    cfg._attn_implementation = "eager"
    return cfg


def _layer(cfg, ck: Checkpoint, prefix: str, i: int, dtype=None):
    """transformers' decoder layer ``i`` in ``dtype`` (bf16), its weights from the checkpoint; its n-gram rows read on
    demand."""

    import torch
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    dtype = dtype or torch.bfloat16
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, i)
    base = f"{prefix}layers.{i}."
    if layer.ple is not None:                         # the 20 GB table: never allocated, its shards read by row
        emb = layer.ple.ple_embedding
        del emb.ngram_embedding
    layer = layer.to_empty(device="cpu").to(dtype)
    state = {}
    for key in layer.state_dict():
        if key.startswith("mlp.experts."):
            continue
        if not ck.has(base + key) and ".ple_embedding." in key:     # hashing buffers the checkpoint may omit
            continue
        state[key] = ck.weight(base + key.removesuffix(".weight")) if key.endswith(".weight") else ck.raw(base + key)
    e, mlp = cfg.num_experts, base + "mlp.experts."
    if ck.has(mlp + "gate_up_proj"):                                     # a stacked BF16 layout
        state["mlp.experts.gate_up_proj"] = ck.raw(mlp + "gate_up_proj")
        state["mlp.experts.down_proj"] = ck.raw(mlp + "down_proj")
    else:
        gu = torch.empty((e, 2 * cfg.moe_intermediate_size, cfg.hidden_size), dtype=dtype)
        dn = torch.empty((e, cfg.hidden_size, cfg.moe_intermediate_size), dtype=dtype)
        for x in range(e):
            gu[x] = torch.cat([ck.weight(f"{mlp}{x}.gate_proj"), ck.weight(f"{mlp}{x}.up_proj")])
            dn[x] = ck.weight(f"{mlp}{x}.down_proj")
        state["mlp.experts.gate_up_proj"], state["mlp.experts.down_proj"] = gu, dn
    want = layer.state_dict()
    state = {k: v.reshape(want[k].shape) if v.shape != want[k].shape and v.numel() == want[k].numel() else v
             for k, v in state.items()}                                  # conv1d: [C, 4] or [C, 1, 4]
    missing = set(want) - set(state)
    layer.load_state_dict(state, strict=False)
    if layer.ple is not None:
        emb = layer.ple.ple_embedding
        if missing:                                   # rebuilt as transformers' _init_weights does
            emb.layer_multipliers.copy_(M._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size,
                                                                   emb.ple_layer_index, emb.seed))
            emb.ngram_heads_vocab_sizes.copy_(torch.tensor(emb.head_vocab_sizes, dtype=torch.long))
            emb.ngram_heads_offsets.copy_(torch.tensor(emb.head_offsets, dtype=torch.long))
        emb.ngram_embedding = ShardRows(ck, base + "ple.ple_embedding.ngram_embedding", dtype)
    elif missing:
        raise ValueError(f"layer {i}: no checkpoint tensors for {sorted(missing)}")
    return layer


def token_ids(model: str, long: bool) -> dict[str, list[int]]:
    """The prompts rendered through the checkpoint's template and tokenizer (thinking off)."""

    from tokenizers import Tokenizer

    from tensorfold.cuda.server import ChatTemplate
    from tensorfold.families.qwen4_exp import text_dir

    view = text_dir(Path(model))
    tok, template = Tokenizer.from_file(str(view / "tokenizer.json")), ChatTemplate(view)
    return {name: tok.encode(template.render(m, tools=t, enable_thinking=False), add_special_tokens=False).ids
            for name, (m, t) in prompts(long).items()}


def reference(model: str, out: str, long: bool, fp32: bool = False, layers: list[int] | None = None) -> None:
    import torch

    seqs = token_ids(model, long)
    np.savez(out, names=np.array(list(seqs)),
             **run_reference(Path(model), seqs, torch.float32 if fp32 else torch.bfloat16, layers or []))
    print(f"saved {out}")


def run_reference(root: Path, seqs: dict[str, list[int]], dtype=None, layers: list[int] | None = None
                  ) -> dict[str, np.ndarray]:
    """transformers' forward of each id list in ``dtype`` (bf16), a layer at a time: ids, layer 0's and the last
    layer's streams (and each of ``layers``'), top-20 logits and logsumexp by row."""

    import torch
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    dtype = dtype or torch.bfloat16
    cfg = _text_config(root)
    ck = Checkpoint(root)
    kept = {0, cfg.num_hidden_layers - 1, *(layers or [])}
    prefix = next(p for p in ("model.language_model.", "model.") if ck.has(p + "embed_tokens.weight"))

    class Lazy(torch.nn.Module):
        """Layer ``i`` built for its call and freed after; layer 0's and the last one's outputs kept."""

        def __init__(self, i: int, keep: dict) -> None:
            super().__init__()
            self.i, self.keep = i, keep

        def forward(self, hidden_states, **kw):
            y = _layer(cfg, ck, prefix, self.i, dtype)(hidden_states, **kw)
            if self.i in kept:
                self.keep[self.i] = y[0].float().numpy()
            print(f"  layer {self.i}", flush=True)
            return y

    with torch.device("meta"):
        net = M.Qwen4ExpTextModel(cfg)
    net.embed_tokens = torch.nn.Embedding.from_pretrained(ck.raw(prefix + "embed_tokens.weight").to(dtype))
    net.rotary_emb = M.Qwen4ExpTextRotaryEmbedding(config=cfg)
    mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False).to(dtype)
    mixer.load_state_dict({k: ck.weight(prefix + "hyper_connection_mixer." + k.removesuffix(".weight"))
                           for k in mixer.state_dict()})
    net.hyper_connection_mixer = mixer
    head = ck.weight("lm_head").to(dtype)
    saved = {}
    for name, ids in seqs.items():
        keep: dict[int, np.ndarray] = {}
        net.layers = torch.nn.ModuleList([Lazy(i, keep) for i in range(cfg.num_hidden_layers)])
        print(f"{name}: {len(ids)} tokens", flush=True)
        with torch.no_grad():
            h = net(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
            logits = (h.to(dtype) @ head.t()).float()
        top = logits.topk(TOP, dim=-1)
        saved |= {f"{name}.ids": np.array(ids, dtype=np.int64), f"{name}.layer0": keep[0],
                  f"{name}.last": keep[cfg.num_hidden_layers - 1], f"{name}.top_ids": top.indices.numpy(),
                  f"{name}.top_logits": top.values.numpy(), f"{name}.lse": torch.logsumexp(logits, -1).numpy()}
        saved |= {f"{name}.L{i}": keep[i] for i in sorted(set(layers or []))}
    return saved


def engine(model: str, ref: str, out: str, layers: list[int] | None = None, kv: str = "bf16") -> None:
    from dataclasses import replace

    import torch

    from tensorfold.families.qwen4_exp.cuda.decode import Engine
    from tensorfold.families.qwen4_exp.cuda.forward import commit, forward
    from tensorfold.cuda.nvfp4 import experts_ck
    from tensorfold.families.qwen4_exp.cuda.weights import load

    # TENSORFOLD_PROMPT_EXPERTS_W4A4=1 with TENSORFOLD_W4A4_MIN_ROWS=1: every 16-row chunk takes the W4A4 experts, the
    # bits a prompt row gets in a long chunk (its codes and sums never depend on the other rows)
    experts_ck.use(experts_ck.read())
    z = np.load(ref)
    w = load(model, mtp=False, draft_vocab=None)
    longest = max(len(z[f"{n}.ids"]) for n in z["names"])
    e = Engine(w, capacity=longest + 64, max_rows=16, prefill_rows=16, graphs=False, kv_dtype=kv)
    saved = {}
    with torch.no_grad():
        for name in z["names"]:
            ids = z[f"{name}.ids"].tolist()
            passes = [("layer0", replace(w, layers=w.layers[:1]))]
            passes += [(f"L{i}", replace(w, layers=w.layers[:i + 1])) for i in sorted(set(layers or []))]
            for tag, ww in [*passes, ("last", w)]:
                e.reset()
                streams, tops, vals, lses = [], [], [], []
                for s in range(0, len(ids), 16):
                    chunk = ids[s:s + 16]
                    logits = forward(ww, e.st, e.buf, chunk, logits=tag == "last")
                    streams.append(e.buf.streams[:len(chunk)].float().cpu().numpy())
                    if tag == "last":
                        lg = logits.float()
                        t = lg.topk(TOP, dim=-1)
                        tops.append(t.indices.cpu().numpy())
                        vals.append(t.values.cpu().numpy())
                        lses.append(torch.logsumexp(lg, -1).cpu().numpy())
                    commit(ww, e.st, e.buf, len(chunk), len(chunk))
                saved[f"{name}.{tag}"] = np.concatenate(streams)
            saved |= {f"{name}.top_ids": np.concatenate(tops), f"{name}.top_logits": np.concatenate(vals),
                      f"{name}.lse": np.concatenate(lses)}
            print(f"{name}: {len(ids)} rows", flush=True)
    np.savez(out, names=z["names"], **saved)
    print(f"saved {out}")


def compare(ref: str, got: str) -> dict:
    a, b = np.load(ref), np.load(got)
    report = {}
    for name in a["names"]:
        row = {}
        for tag in ("layer0", "last"):
            x, y = a[f"{name}.{tag}"].astype(np.float64), b[f"{name}.{tag}"].astype(np.float64)
            rel = np.linalg.norm(x - y, axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-30)
            row[tag] = {"rel_mean": float(rel.mean()), "rel_max": float(rel.max())}
        for key in sorted((k for k in a.files if k.startswith(f"{name}.L") and k in b.files),
                          key=lambda k: int(k.rsplit(".L", 1)[1])):
            x, y = a[key].astype(np.float64), b[key].astype(np.float64)
            rel = np.linalg.norm(x - y, axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-30)
            row.setdefault("layers", {})[key.rsplit(".", 1)[1]] = float(rel.mean())
        top1 = a[f"{name}.top_ids"][:, 0] == b[f"{name}.top_ids"][:, 0]
        ids = a[f"{name}.top_ids"]
        p_log = a[f"{name}.top_logits"] - a[f"{name}.lse"][:, None]
        # the engine's log-probability of the reference's top-20 ids: from its own top 20 where present, else
        # bounded above by its 20th logit (so the KL is a lower bound there)
        q_log = np.empty_like(p_log)
        for r in range(ids.shape[0]):
            have = dict(zip(b[f"{name}.top_ids"][r].tolist(), b[f"{name}.top_logits"][r].tolist()))
            floor = b[f"{name}.top_logits"][r, -1]
            q_log[r] = [have.get(i, floor) for i in ids[r].tolist()]
        q_log -= b[f"{name}.lse"][:, None]
        kl = (np.exp(p_log) * (p_log - q_log)).sum(-1)
        row |= {"rows": int(len(top1)), "top1": float(top1.mean()), "kl_mean": float(kl.mean()),
                "kl_max": float(kl.max())}
        report[str(name)] = row
        print(f"{name}: {row['rows']} rows, layer0 rel {row['layer0']['rel_mean']:.2e} "
              f"(max {row['layer0']['rel_max']:.2e}), last rel {row['last']['rel_mean']:.2e}, "
              f"top-1 {row['top1']:.1%}, KL {row['kl_mean']:.4f} (max {row['kl_max']:.3f})")
        if "layers" in row:
            print(f"{name}: by layer, rel " + " ".join(f"{k} {v:.2e}" for k, v in row["layers"].items()))
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("model")
    r.add_argument("out")
    r.add_argument("--long", action="store_true")
    r.add_argument("--fp32", action="store_true")
    r.add_argument("--layers", type=lambda t: [int(x) for x in t.split(",")], default=[])
    i = sub.add_parser("ids")
    i.add_argument("model")
    i.add_argument("out")
    i.add_argument("--long", action="store_true")
    g = sub.add_parser("engine")
    g.add_argument("model")
    g.add_argument("ref")
    g.add_argument("out")
    g.add_argument("--layers", type=lambda t: [int(x) for x in t.split(",")], default=[])
    g.add_argument("--kv", choices=["bf16", "int8", "int4"], default="bf16")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("got")
    a = p.parse_args(argv)
    if a.cmd == "reference":
        reference(a.model, a.out, a.long, a.fp32, a.layers)
    elif a.cmd == "ids":
        seqs = token_ids(a.model, a.long)
        np.savez(a.out, names=np.array(list(seqs)), **{f"{n}.ids": np.array(v, dtype=np.int64) for n, v in seqs.items()})
        print(f"saved {a.out}: " + ", ".join(f"{n} {len(v)}" for n, v in seqs.items()))
    elif a.cmd == "engine":
        engine(a.model, a.ref, a.out, a.layers, a.kv)
    else:
        compare(a.ref, a.got)


if __name__ == "__main__":
    main(sys.argv[1:])
