"""Qwen4-35B-A3B recipe C1: RadixArk's NVFP4 checkpoint with its BF16 dense projections and head in FP8.

    python tools/qwen4_requant.py SRC OUT [--hc]

Each requantized linear becomes e4m3 ``weight`` [n, K] and an fp32 ``weight_scale_inv`` [n, K/64]: a scale a row and
64 inputs, amax / 448, rounded to nearest even (Mia's rule; notes tf-runs/qwen4-1211/QUANT.md section 4). The loader
reads that shape as 1x64 blocks (``weights.fp8_block``).

Requantized: DeltaNet ``in_proj_qkv``, ``in_proj_z``, ``out_proj``; attention ``q/k/v/o_proj`` and the indexer's
``index_qk_proj``; the shared expert's gate, up and down; ``lm_head``. ``--hc`` (arm C2) adds the hyper-connections'
``input_mix_weight_down/up`` and ``block_inject_weight`` and the final mixer. Routers, ``shared_expert_gate``,
``in_proj_a/b``, conv, norms, embeddings, PLE, the n-gram table, the routed experts and the MTP layer stay as shipped.

OUT links every file of SRC, so the expert shards are reused, and adds one ``fp8-*.safetensors`` a layer and one for
the head. The index points the requantized names at those files; the BF16 originals stay in the linked shards,
unindexed. ``requant.json`` records each tensor's relative squared error and each new file's sha256. Exit 1 when a
class's worst error is above 3e-3 (QUANT.md's stop line); the files are written either way.

One tensor is held at a time, the head in row chunks: the process stays near 3 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

DENSE = re.compile(r"layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                   r"|self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
                   r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.weight$")
HC = re.compile(r"((attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)"
                r"|hyper_connection_mixer\.input_mix_weight_(down|up))\.weight$")
HEAD = "lm_head.weight"
STOP = 3e-3
ROWS = 16384


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """bf16 [n, K] -> (e4m3 [n, K], fp32 [n, K/64], relative squared error): a group's amax maps to 448."""

    n, k = w.shape
    if k % 64:
        raise ValueError(f"[{n}, {k}]: K is not a multiple of 64")
    codes = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    scales = torch.empty((n, k // 64), dtype=torch.float32)
    err = ref = 0.0
    for r in range(0, n, ROWS):
        g = w[r:r + ROWS].float().view(-1, k // 64, 64)
        top = g.abs().amax(-1)
        s = torch.where(top > 0, top / 448.0, torch.ones_like(top))
        c = (g / s[..., None]).to(torch.float8_e4m3fn)
        codes[r:r + ROWS], scales[r:r + ROWS] = c.view(-1, k), s
        err += float(((c.float() * s[..., None] - g) ** 2).sum())
        ref += float((g ** 2).sum())
    return codes, scales, err / max(ref, 1e-30)


def targets(names, hc: bool) -> dict[str, str]:
    """The weights to requantize by their output file's tag (``L07``, ``head``); the MTP layer is left out."""

    out = {}
    for name in names:
        if name.startswith("mtp."):
            continue
        if name == HEAD:
            out[name] = "head"
        elif DENSE.search(name) or (hc and HC.search(name)):
            m = re.search(r"layers\.(\d+)\.", name)
            out[name] = f"L{int(m.group(1)):02d}" if m else "mixer"
    return out


def kind(name: str) -> str:
    if name == HEAD:
        return "head"
    if HC.search(name):
        return "hc"
    return re.sub(r".*layers\.\d+\.", "", name).removesuffix(".weight").replace("indexer.", "")


def main(argv: list[str] | None = None) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--hc", action="store_true", help="arm C2: the hyper-connection matrices in FP8 too")
    a = p.parse_args(argv)
    src, out = Path(a.src).resolve(), Path(a.out)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    where = index["weight_map"]
    chosen = targets(where, a.hc)
    if HEAD not in chosen:
        raise SystemExit(f"{src}: no {HEAD} in the index")
    out.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():                      # configs, tokenizer-compat/, every shard: linked, never copied
        if item.name in ("model.safetensors.index.json", "requant.json") or item.name.startswith("fp8-"):
            continue
        link = out / item.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(item)

    groups: dict[str, list[str]] = {}
    for name, tag in chosen.items():
        groups.setdefault(tag, []).append(name)
    report: dict = {"source": str(src), "block": [1, 64], "rule": "amax/448, round to nearest even", "hc": a.hc,
                    "tensors": {}, "files": {}}
    t0 = time.perf_counter()
    for tag, members in sorted(groups.items()):
        tensors: dict[str, torch.Tensor] = {}
        for name in sorted(members):
            with safe_open(str(src / where[name]), "pt", device="cpu") as f:
                w = f.get_tensor(name)
            if w.dtype != torch.bfloat16:
                raise SystemExit(f"{name}: {w.dtype}; only BF16 sources are requantized")
            codes, scales, rel = quantize(w)
            base = name.removesuffix(".weight")
            tensors[name], tensors[base + ".weight_scale_inv"] = codes, scales
            report["tensors"][name] = {"shape": list(w.shape), "rel_mse": rel}
            del w
        file = f"fp8-{tag}.safetensors"
        save_file(tensors, str(out / file), metadata={"format": "pt"})
        for name in tensors:
            where[name] = file
        report["files"][file] = hashlib.sha256((out / file).read_bytes()).hexdigest()
        worst = max(report["tensors"][n]["rel_mse"] for n in members)
        print(f"{tag}: {len(members)} tensors, worst relative error {worst:.5f}, {time.perf_counter() - t0:.0f} s",
              flush=True)
    worst_by_kind: dict[str, float] = {}
    for name, row in report["tensors"].items():
        worst_by_kind[kind(name)] = max(worst_by_kind.get(kind(name), 0.0), row["rel_mse"])
    report["worst_by_class"] = worst_by_kind
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))
    (out / "requant.json").write_text(json.dumps(report, indent=1))
    over = {k: v for k, v in worst_by_kind.items() if v > STOP}
    print("worst by class: " + ", ".join(f"{k} {v:.5f}" for k, v in sorted(worst_by_kind.items())))
    if over:
        print(f"above {STOP}: {sorted(over)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
