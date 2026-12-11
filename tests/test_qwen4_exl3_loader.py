"""Mia's Qwen4-35B-A3B EXL3 v2 layout through the fork's EXL3 loader, on the CPU (its two CUDA stream calls stubbed).

The pack (Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB, 9-10 Dec 2026) stores the trunk, experts, head and MTP head as
trellis groups with the mul1 codebook. The n-gram table sits in ``ngram_embedding.safetensors``, outside the index: 128
shards of 4-bit rows, each a scale word plus 128 values (33 int16 words), with a bias a head. Flash Next's rows hold 160
values. The loader takes the row width from the config, so both models' tables load. A tiny pack of each shape checks
the widths it reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

LM = "model.language_model."


def _text(hidden: int, nk: int, nv: int, ple_dim: int) -> dict:
    return {"model_type": "qwen4_moe_text", "hidden_size": hidden, "num_hidden_layers": 4, "vocab_size": 256,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 64, "linear_num_key_heads": nk, "linear_num_value_heads": nv,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128, "hc_count": 4, "hc_lowrank": 128, "indexer_n_heads": 4,
            "indexer_head_dim": 128, "indexer_budget": 128, "indexer_compress_ratio": 4, "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
            "ngram_vocab_size_base": 4096, "make_ngram_vocab_size_divisible_by": 128, "split_ngram_parts": 4,
            "seed": 1234, "rms_norm_eps": 1e-6, "eos_token_id": 0, "bos_token_id": 0,
            "rope_parameters": {"rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10], "mrope_interleaved": True}}


def write_pack(d: Path, *, hidden: int, nk: int, nv: int, ple_dim: int, bits: int = 4) -> Path:
    """An EXL3 pack in Mia's layout: trellis groups (4 bits, mul1), fp16 HC/PLE/norms, the table beside the index."""

    from tensorfold.families.qwen4_exp.cuda.weight_types import Config

    d.mkdir(parents=True)
    text = _text(hidden, nk, nv, ple_dim)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": text}))
    (d / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3", "codebook": "mul1"}))
    g = torch.Generator().manual_seed(0)
    t: dict[str, torch.Tensor] = {}

    def f16(*shape, scale=0.02):
        return (torch.randn(*shape, generator=g) * scale).half()

    def x3(name: str, n: int, k: int) -> None:
        t[name + ".trellis"] = torch.randint(-2**15, 2**15, (k // 16, n // 16, 16 * bits), generator=g,
                                             dtype=torch.int32).to(torch.int16)
        t[name + ".suh"] = torch.where(torch.rand(k, generator=g) < 0.5, -1.0, 1.0).half()
        t[name + ".svh"] = (torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0) * 0.01).half()
        t[name + ".mul1"] = torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32)

    S, D, low = text["hc_count"], hidden, text["hc_lowrank"]

    def hc(name: str, inject: bool) -> None:
        t[name + ".input_mix_weight_down.weight"] = f16(low, S * D)
        t[name + ".input_mix_weight_up.weight"] = f16(S * D, low)
        t[name + ".hc_norm.weight"] = f16(S * D, scale=0.05)
        if inject:
            t[name + ".block_inject_weight.weight"] = f16(S, S * D)

    def block(b: str, kind: str) -> None:
        hc(b + ".attn_hyper_connection", True)
        hc(b + ".mlp_hyper_connection", True)
        if kind == "linear_attention":
            conv = 2 * nk * 128 + nv * 128
            x3(b + ".linear_attn.in_proj_qkv", conv, D)
            x3(b + ".linear_attn.in_proj_z", nv * 128, D)
            x3(b + ".linear_attn.out_proj", D, nv * 128)
            t[b + ".linear_attn.in_proj_a.weight"], t[b + ".linear_attn.in_proj_b.weight"] = f16(nv, D), f16(nv, D)
            t[b + ".linear_attn.conv1d.weight"] = f16(conv, 1, 4)
            t[b + ".linear_attn.A_log"], t[b + ".linear_attn.dt_bias"] = torch.zeros(nv), torch.zeros(nv)
            t[b + ".linear_attn.norm.weight"] = f16(128)
        else:
            x3(b + ".self_attn.q_proj", 2 * 2 * 64, D)
            x3(b + ".self_attn.k_proj", 2 * 64, D)
            x3(b + ".self_attn.v_proj", 2 * 64, D)
            x3(b + ".self_attn.indexer.index_qk_proj", 5 * 128, D)
            x3(b + ".self_attn.o_proj", D, 2 * 64)
            for nm, size in (("q_norm", 64), ("k_norm", 64), ("indexer.q_layernorm", 128),
                             ("indexer.k_layernorm", 128)):
                t[f"{b}.self_attn.{nm}.weight"] = f16(size, scale=0.05)
        t[b + ".mlp.gate.weight"], t[b + ".mlp.shared_expert_gate.weight"] = f16(4, D), f16(1, D)
        for e in [str(i) for i in range(4)]:
            x3(f"{b}.mlp.experts.{e}.gate_proj", 128, D)
            x3(f"{b}.mlp.experts.{e}.up_proj", 128, D)
            x3(f"{b}.mlp.experts.{e}.down_proj", D, 128)
        x3(b + ".mlp.shared_expert.gate_proj", 128, D)
        x3(b + ".mlp.shared_expert.up_proj", 128, D)
        x3(b + ".mlp.shared_expert.down_proj", D, 128)

    t[LM + "embed_tokens.weight"] = torch.randn(256, D, generator=g).to(torch.bfloat16)
    for i, kind in enumerate(text["layer_types"]):
        block(f"{LM}layers.{i}", kind)
    p = f"{LM}layers.1.ple."
    t[p + "key_proj.weight"], t[p + "value_proj.weight"] = f16(S * D, ple_dim), f16(D, ple_dim)
    for nm in ("norm_key", "norm_query", "norm_conv"):
        t[p + nm + ".weight"] = f16(S * D, scale=0.05)
    t[p + "conv1d.weight"] = f16(S * D, 1, 4)
    hc(LM + "hyper_connection_mixer", False)
    x3("lm_head", 256, D)
    save_file(t, str(d / "model-00001-of-00001.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors"
                                                                               for n in t}}))
    ngram = Config.read(d).ngram(0)                   # the hashing the loader checks the shipped buffers against
    words, base = 1 + ngram.dims * bits // 16, p + "ple_embedding.ngram_embedding."
    per = ngram.rows // text["split_ngram_parts"]
    table = {f"{base}shard_{i}.trellis": torch.randint(-2**15, 2**15, (per, words), generator=g,
                                                       dtype=torch.int32).to(torch.int16)
             for i in range(text["split_ngram_parts"])}
    table |= {base + "head_bias": f16(ngram.heads, ngram.dims), base + "head_offsets": torch.from_numpy(
        ngram.head_offsets), base + "head_vocab_sizes": torch.from_numpy(ngram.head_sizes),
              base + "layer_multipliers": torch.from_numpy(np.asarray(ngram.multipliers, dtype=np.int64))}
    save_file(table, str(d / "ngram_embedding.safetensors"))
    return d


class _Event:
    def synchronize(self) -> None:
        pass


class _Experts:
    """What the grouped expert kernel would be packed from (it packs on the GPU only): each projection's widths."""

    def __init__(self, gate, up, down, codebook, device) -> None:
        self.keep: list = []
        self.widths = {p: {(16 * t.shape[0], 16 * t.shape[1]) for t, _, _ in parts}
                       for p, parts in (("gate", gate), ("up", up), ("down", down))}
        self.count, self.codebook = len(gate), codebook


@pytest.fixture
def cpu_loader(monkeypatch):
    from tensorfold.cuda.exl3 import experts as x3experts

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: type("S", (), {"record_event": _Event})())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(x3experts, "prepare", lambda g, u, dn, cb, device: _Experts(g, u, dn, cb, device))
    monkeypatch.setattr(x3experts, "Scratch", lambda *a, **k: None)
    from tensorfold.families.qwen4_exp.cuda.weights import load

    return lambda d: load(d, device="cpu", mtp=False, draft_vocab=None)


@pytest.mark.parametrize("name, hidden, nk, nv, ple_dim, dims", [("flash_next", 256, 2, 6, 2560, 160),
                                                                  ("qwen4", 256, 2, 4, 2048, 128)])
def test_the_exl3_loader_reads_each_models_widths_and_table(tmp_path, cpu_loader, name, hidden, nk, nv, ple_dim,
                                                            dims):
    from tensorfold.families.qwen4_exp.cuda import gdn
    from tensorfold.families.qwen4_exp.cuda.exl3_pack import NgramTable

    d = write_pack(tmp_path / name, hidden=hidden, nk=nk, nv=nv, ple_dim=ple_dim)
    w = cpu_loader(d)
    assert w.x3 is not None and len(w.layers) == 4
    g = w.layers[0].gdn
    assert g.conv.shape == (gdn.widths(nk, nv)[0], 4) and g.a_log.shape == (nv,)
    table = w.layers[1].ple.table.table
    assert isinstance(table, NgramTable) and table.dh == dims and table.bits == 4
    assert table.words_per_row == 1 + dims * 4 // 16                     # 33 words for Qwen4, 41 for Flash Next
    assert tuple(table.head_bias.shape) == (16, dims) and w.layers[1].ple.ngram.dims == dims
    assert w.x3.ple_dev.shape[1] == table.words_per_row
    ex = w.layers[0].moe.experts                                          # 4 routed and the shared one, (K, N)
    assert ex.count == 5 and ex.codebook == "mul1"
    assert ex.widths == {"gate": {(hidden, 128)}, "up": {(hidden, 128)}, "down": {(128, hidden)}}


def test_a_row_width_the_config_does_not_give_is_refused(tmp_path):
    from types import SimpleNamespace

    from tensorfold.families.qwen4_exp.cuda import exl3_pack

    rows = np.zeros((3, 33), dtype=np.int16)                             # Qwen4's 4-bit rows of 128 values
    (tmp_path / "t.bin").write_bytes(rows.tobytes())
    pk = SimpleNamespace(dir=tmp_path, entry={"t.trellis": ("t.bin", 0, rows.nbytes, "I16", [3, 33])}.__getitem__,
                         get={"t.head_bias": torch.zeros(16, 128), "t.head_offsets": torch.zeros(16, dtype=torch.int64),
                              "t.head_vocab_sizes": torch.ones(16, dtype=torch.int64),
                              "t.layer_multipliers": torch.ones(3)}.__getitem__)
    assert exl3_pack.NgramTable(pk, "t.", 1, "cpu", 128).bits == 4
    with pytest.raises(ValueError, match="160 values"):
        exl3_pack.NgramTable(pk, "t.", 1, "cpu")                          # Flash Next's default width
