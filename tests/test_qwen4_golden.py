"""tools/qwen4_golden.py's CPU side (W0): the layer-at-a-time reference equals transformers' own whole model.

A tiny checkpoint in RadixArk's layout (NVFP4 experts, FP8 n-gram shards with one scale, BF16 dense) goes through
two paths. The harness builds each decoder layer from meta tensors and reads n-gram rows from the shards. Transformers'
``Qwen4ExpTextModel`` holds every weight, the table among them as one ``nn.Embedding``. Layer 0's streams, the last
layer's streams and the logits must match bit for bit. ``compare`` is checked on saved arrays."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_exp")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "cuda"))
import qwen4_golden as G  # noqa: E402
from nvfp4_tiny import write  # noqa: E402

LM = "model.language_model."


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    # low rank 4 = streams: the writer's block_inject rows are its low rank, the checkpoints' are the streams
    d = write(tmp_path_factory.mktemp("golden") / "t", layers=4, nk=2, nv=4, hidden=256, low=4, moe_width=128,
              shared_width=128, prefix=LM, ple_fp8=True,
              model_type="qwen4_moe", mtp=False)
    config = json.loads((d / "config.json").read_text())
    config["text_config"] |= {"indexer_kv_heads": 1, "hidden_act": "silu", "norm_topk_prob": True,
                              "output_gate_type": "sigmoid",
                              "layer_types": ["linear_attention"] * 3 + ["full_attention"]}   # PLE on a DeltaNet layer
    (d / "config.json").write_text(json.dumps(config))
    return d


def _whole_model(root: Path, dtype=torch.bfloat16):
    """transformers' text model and head with every weight resident, the n-gram table concatenated from its shards."""

    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    cfg = G._text_config(root)
    ck = G.Checkpoint(root)
    net = M.Qwen4ExpTextModel(cfg).to(dtype).eval()
    net.rotary_emb = M.Qwen4ExpTextRotaryEmbedding(config=cfg)     # fp32 frequencies, as from_pretrained keeps them
    state = {}
    for key in net.state_dict():
        name = LM + key
        if key.endswith("ngram_embedding.weight"):
            base = name.removesuffix(".weight")
            rows = G.ShardRows(ck, base)
            table = torch.cat([ck.raw(s).float() for s in rows.shards]) * rows.scale
            state[key] = table[:net.state_dict()[key].shape[0]]
        elif ".mlp.experts." in key:
            layer = key.split(".")[1]
            e = cfg.num_experts
            mlp = f"{LM}layers.{layer}.mlp.experts."
            if key.endswith("gate_up_proj"):
                state[key] = torch.stack([torch.cat([ck.weight(f"{mlp}{x}.gate_proj"), ck.weight(f"{mlp}{x}.up_proj")])
                                          for x in range(e)])
            else:
                state[key] = torch.stack([ck.weight(f"{mlp}{x}.down_proj") for x in range(e)])
        elif ck.has(name):
            state[key] = ck.raw(name) if not key.endswith(".weight") else ck.weight(name.removesuffix(".weight"))
    want = net.state_dict()
    state = {k: v.reshape(want[k].shape) for k, v in state.items()}     # the writer's conv1d is [C, 4]
    missing = set(want) - set(state)
    assert missing <= {k for k in missing if ".ple_embedding." in k}, missing
    net.load_state_dict(state, strict=False)
    return net, ck.weight("lm_head").to(dtype), cfg


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_layer_at_a_time_reference_equals_the_whole_model(tiny, dtype):
    ids = [5, 17, 99, 250, 7, 64, 30, 11, 12, 13, 0, 44, 45]           # 0 is the end token: the n-gram hash resets
    got = G.run_reference(tiny, {"p": ids}, dtype, [1, 2])
    net, head, cfg = _whole_model(tiny, dtype)
    layers = {}
    hooks = [net.layers[i].register_forward_hook(lambda m, a, y, i=i: layers.__setitem__(i, y[0].float().numpy()))
             for i in range(cfg.num_hidden_layers)]
    with torch.no_grad():
        h = net(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        logits = (h.to(dtype) @ head.t()).float()
    for hook in hooks:
        hook.remove()
    assert cfg.ple_layer_ids and any(net.layers[i].ple is not None for i in range(cfg.num_hidden_layers))
    assert np.isfinite(got["p.last"]).all() and got["p.layer0"].shape == (len(ids), cfg.hc_count * cfg.hidden_size)
    assert np.array_equal(got["p.layer0"], layers[0])
    assert np.array_equal(got["p.last"], layers[cfg.num_hidden_layers - 1])
    assert np.array_equal(got["p.L1"], layers[1]) and np.array_equal(got["p.L2"], layers[2])
    assert np.array_equal(got["p.top_ids"], logits.topk(G.TOP, -1).indices.numpy())
    assert np.array_equal(got["p.lse"], torch.logsumexp(logits, -1).numpy())


def test_compare_reads_agreement_and_kl(tmp_path):
    rng = np.random.default_rng(0)
    rows, width, vocab = 6, 32, 50
    logits = rng.normal(size=(rows, vocab)).astype(np.float32)
    top = np.argsort(-logits, -1)[:, :G.TOP]

    def save(path, lg, streams):
        t = np.argsort(-lg, -1)[:, :G.TOP]
        lse = np.log(np.exp(lg.astype(np.float64)).sum(-1)).astype(np.float32)
        np.savez(path, names=np.array(["p"]), **{"p.ids": np.arange(rows), "p.layer0": streams, "p.last": streams,
                                                 "p.L3": streams,
                                                 "p.top_ids": t, "p.top_logits": np.take_along_axis(lg, t, -1),
                                                 "p.lse": lse})

    streams = rng.normal(size=(rows, width)).astype(np.float32)
    save(tmp_path / "a.npz", logits, streams)
    save(tmp_path / "b.npz", logits, streams)
    same = G.compare(str(tmp_path / "a.npz"), str(tmp_path / "b.npz"))["p"]
    assert same["top1"] == 1.0 and abs(same["kl_mean"]) < 1e-6 and same["layer0"]["rel_max"] == 0.0
    moved = logits.copy()
    moved[0, top[0, 0]] -= 10.0                                      # row 0's argmax falls
    save(tmp_path / "c.npz", moved, streams * 1.01)
    diff = G.compare(str(tmp_path / "a.npz"), str(tmp_path / "c.npz"))["p"]
    assert diff["top1"] == pytest.approx(5 / 6) and diff["kl_max"] > 0.05      # a lower bound: the id left the engine's top 20
    assert diff["last"]["rel_mean"] == pytest.approx(0.01, rel=1e-3)
    assert same["layers"] == {"L3": 0.0} and diff["layers"]["L3"] == pytest.approx(0.01, rel=1e-3)
    json.dumps(diff)
