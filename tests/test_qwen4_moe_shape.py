"""Qwen4-35B-A3B on Flash Next's engine (CPU): the family claims ``qwen4_moe``, every width comes from config.json,
the DeltaNet kernels dispatch Qwen4's head counts, RadixArk's NVFP4 layout loads, and the text files come from
``tokenizer-compat/``. Flash Next's widths are pinned beside Qwen4's, so a generalization that moves them fails here.

The text configs are copied from the published checkpoints (11 Dec 2026): nvidia/Qwen3.8-Flash-Next-FP4-Local
b9ce18a6 and RadixArk/Qwen4-35B-A3B-NVFP4 b5e5f103, without their layer lists (built below) and quantization blocks."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")          # the CUDA weights import their triton kernels (importable without a GPU)

import torch  # noqa: E402

from tensorfold.families import detect, qwen4_exp  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import gdn  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.weights import Config  # noqa: E402

CUDA_DIR = Path(qwen4_exp.__file__).parent / "cuda"
SHARED = {
    "head_dim": 256, "num_key_value_heads": 2, "linear_num_key_heads": 16, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "hc_count": 4, "heads_per_ngram": 8, "ngram_size": 3,
    "split_ngram_parts": 128, "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_conv_kernel_size": 4, "rms_norm_eps": 1e-06,
    "vocab_size": 248320, "eos_token_id": 248044, "bos_token_id": 248044, "partial_rotary_factor": 0.25,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
}
FLASH_NEXT = {**SHARED, "model_type": "qwen4_exp_text", "hidden_size": 2560, "ple_embed_dim": 2560,
              "num_hidden_layers": 48, "num_attention_heads": 24, "linear_num_value_heads": 48, "num_experts": 512,
              "num_experts_per_tok": 10, "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
              "hc_lowrank": 320, "ngram_vocab_size_base": 20000000, "make_ngram_vocab_size_divisible_by": 128,
              "max_position_embeddings": 262144}
QWEN4 = {**SHARED, "model_type": "qwen4_moe_text", "hidden_size": 2048, "ple_embed_dim": 2048,
         "num_hidden_layers": 40, "num_attention_heads": 16, "linear_num_value_heads": 32, "num_experts": 256,
         "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
         "hc_lowrank": 256, "ngram_vocab_size_base": 10000000, "make_ngram_vocab_size_divisible_by": 512,
         "max_position_embeddings": 1048576}
GENERATION = {"bos_token_id": 248044, "eos_token_id": [248046, 248044], "temperature": 1.0, "top_k": 20,
              "top_p": 0.95}


def checkpoint(path: Path, model_type: str, text: dict) -> Path:
    layers = text["num_hidden_layers"]
    text = {**text, "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)]}
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type, "text_config": text}))
    (path / "generation_config.json").write_text(json.dumps(GENERATION))
    return path


# (hidden, layers, DeltaNet layers, attention heads, key heads, value heads, conv channels, projection row,
#  experts, top-k, expert width, shared width, HC low rank, n-gram rows a shard, n-gram row width)
WIDTHS = {
    "flash_next": (2560, 48, 36, 24, 16, 48, 10240, 16480, 512, 10, 640, 640, 320, 2_500_012, 160),
    "qwen4": (2048, 40, 30, 16, 16, 32, 8192, 12352, 256, 8, 512, 512, 256, 1_250_028, 128),
}


@pytest.mark.parametrize("name, model_type, text", [("flash_next", "qwen4_exp", FLASH_NEXT),
                                                     ("qwen4", "qwen4_moe", QWEN4)])
def test_every_width_comes_from_the_config(tmp_path, name, model_type, text):
    c = Config.read(checkpoint(tmp_path, model_type, text))
    conv, row = gdn.widths(c.nk, c.nv)
    ngram = c.ngram(0)
    got = (c.hidden, c.layers, c.layer_types.count("linear"), c.heads, c.nk, c.nv, conv, row, c.experts, c.top_k,
           c.moe_width, c.shared_width, c.low, ngram.rows // c.ngram_shards, ngram.dims)
    assert got == WIDTHS[name]
    assert c.conv_dim == conv and c.ple_layers == [1] and c.top_blocks == 512
    assert c.eos == (248044, 248046) and c.ple_eos == 248044      # <|im_end|> joins from generation_config.json
    assert c.mrope_section == (11, 11, 10) and c.rotary_dim == 64


def test_the_header_shapes_of_the_published_checkpoints():
    """The projection row and conv channels match the BF16 tensors RadixArk ships (read from the shard headers,
    11 Dec 2026): in_proj_qkv [8192, 2048] + in_proj_z [4096, 2048] + in_proj_b, in_proj_a [32, 2048]."""

    conv, row = gdn.widths(16, 32)
    assert conv == 8192 and row == 8192 + 4096 + 32 + 32
    assert gdn.widths(16, 48) == (gdn.CONV, gdn.PW) == (10240, 16480)      # Flash Next's module defaults hold


def test_qwen4_moe_is_served_by_the_flash_next_family(tmp_path):
    """RadixArk's config.json names model_type qwen4_moe (text_config qwen4_moe_text); detection reads the top level."""

    d = checkpoint(tmp_path, "qwen4_moe", QWEN4)
    family = detect(d)
    assert family.module == "tensorfold.families.qwen4_exp" and family.lanes
    assert "qwen4_moe" in qwen4_exp.MODEL_TYPES and "RadixArk/Qwen4-35B-A3B-NVFP4" in qwen4_exp.NVFP4_MODELS
    assert detect(checkpoint(tmp_path / "fn", "qwen4_exp", FLASH_NEXT)).module == family.module


def test_the_preflight_takes_radixarks_quantization(tmp_path):
    """NVFP4 experts in groups of 16, an FP8 n-gram table and everything else BF16 (its ``ignore`` list) pass."""

    d = checkpoint(tmp_path, "qwen4_moe", QWEN4)
    config = json.loads((d / "config.json").read_text())
    layers = {f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
              for i in range(40)}
    layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    config["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers,
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
                          "group_1": {"weights": {"num_bits": 8, "type": "float"}}},
        "ignore": ["lm_head", "model.language_model.embed_tokens", "model.visual*", "mtp*"]}
    (d / "config.json").write_text(json.dumps(config))
    qwen4_exp.check(d)
    assert Config.read(d).quant == "modelopt" and Config.read(d).nvfp4_group == 16


def _dispatched(source: str, function: str) -> set[tuple[int, int]]:
    """The (key heads, value heads) pairs a host function's if/else chain launches."""

    body = source[source.index(function):]
    body = body[:body.index("\n}\n")]
    return {(int(a), int(b)) for a, b in re.findall(r"nk == (\d+) && nv == (\d+)", body)}


@pytest.mark.parametrize("path, function", [("gdn.cu", "void gdn_chain_cuda"), ("gdn.cu", "void gdn_replay_cuda"),
                                            ("gdn_io.cu", "void gdn_front_cuda"),
                                            ("gdn_io.cu", "void gdn_back_cuda"), ("gdn.cpp", "void chain(")])
def test_the_deltanet_kernels_dispatch_both_models_whole_and_halved(path, function):
    """Upstream 87ea5f637: kernels that named Flash Next's 16/48 heads ran a Qwen4 layer at 48 and returned NaN. Every
    launch site takes the pair the tensors carry, whole and per tensor-parallel rank, for both shapes."""

    source = (CUDA_DIR / path).read_text()
    want = {(16, 48), (8, 24), (16, 32), (8, 16)}
    assert _dispatched(source, function) == want
    assert "nv / 3" not in source                          # the key heads are read from a tensor, not from 48 / 3
    if path == "gdn.cpp":                                  # the binding checks; the kernels live in the .cu files
        return
    kernel = {"void gdn_chain_cuda": "chain_kernel", "void gdn_replay_cuda": "replay_kernel",
              "void gdn_front_cuda": "front_kernel", "void gdn_back_cuda": "back_kernel"}[function]
    for nk, nv in want:
        assert re.search(rf"{kernel}<{nk}, {nv}[,>]", source), (kernel, nk, nv)


def test_the_text_files_come_from_tokenizer_compat(tmp_path, monkeypatch):
    """Qwen4's main tokenizer is tiktoken with remote code; tokenizer-compat/ holds the HF files. The server reads
    one folder, so it gets links to those and to the checkpoint's configs. Flash Next keeps its own folder."""

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    fn = checkpoint(tmp_path / "fn", "qwen4_exp", FLASH_NEXT)
    (fn / "tokenizer.json").write_text("{}")
    assert qwen4_exp.text_dir(fn) == fn

    q4 = checkpoint(tmp_path / "q4", "qwen4_moe", QWEN4)
    assert qwen4_exp.text_dir(q4) == q4                   # no compat folder (yet): nothing to do
    compat = q4 / "tokenizer-compat"
    compat.mkdir()
    for name, text in (("tokenizer.json", '{"t": 1}'), ("tokenizer_config.json", '{"c": 1}'),
                       ("chat_template.jinja", "{{ messages }}")):
        (compat / name).write_text(text)
    view = qwen4_exp.text_dir(q4)
    assert view != q4 and view.is_relative_to(tmp_path / "cache")
    for name, source in (("tokenizer.json", compat), ("tokenizer_config.json", compat),
                         ("chat_template.jinja", compat), ("config.json", q4), ("generation_config.json", q4)):
        assert (view / name).read_text() == (source / name).read_text(), name
    (compat / "chat_template.jinja").write_text("changed")
    assert qwen4_exp.text_dir(q4) == view and (view / "chat_template.jinja").read_text() == "changed"


def test_a_pack_without_a_template_borrows_a_siblings_compat_files(tmp_path, monkeypatch):
    """W1 2026-12-11: Mia's EXL3 v2 pack ships Qwen4's tokenizer.json and the tiktoken tokenizer_config.json, with no
    chat template and no tokenizer-compat/, and its boot died on KeyError 'chat_template'. A sibling checkpoint's
    tokenizer-compat/ serves when its tokenizer.json has the same bytes; one with another tokenizer does not."""

    from tensorfold.cuda.chat_template import ChatTemplate

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    models = tmp_path / "models"
    other = checkpoint(models / "a-other", "qwen4_moe", QWEN4)
    (other / "tokenizer-compat").mkdir()
    for name, text in (("tokenizer.json", '{"other": 1}'), ("tokenizer_config.json", "{}"),
                       ("chat_template.jinja", "wrong")):
        (other / "tokenizer-compat" / name).write_text(text)
    donor = checkpoint(models / "b-radixark", "qwen4_moe", QWEN4)
    (donor / "tokenizer-compat").mkdir()
    for name, text in (("tokenizer.json", '{"t": 1}'), ("tokenizer_config.json", '{"eos_token": "<|im_end|>"}'),
                       ("chat_template.jinja", "{% for m in messages %}{{ m.content }}{% endfor %}")):
        (donor / "tokenizer-compat" / name).write_text(text)
    pack = checkpoint(models / "c-exl3", "qwen4_moe", QWEN4)
    (pack / "tokenizer.json").write_text('{"t": 1}')
    (pack / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4Tokenizer"}')

    view = qwen4_exp.text_dir(pack)
    assert view != pack
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (view / name).resolve() == (donor / "tokenizer-compat" / name).resolve(), name
    assert (view / "config.json").resolve() == (pack / "config.json").resolve()
    template = ChatTemplate(view)
    assert template.specials == {"eos_token": "<|im_end|>"}
    assert template.template.render(messages=[{"content": "hi"}]) == "hi"

    (pack / "tokenizer.json").write_text('{"t": 2}')                  # no sibling has this tokenizer
    assert qwen4_exp.text_dir(pack) == pack


def test_mias_real_pack_gets_qwen4s_template(tmp_path, monkeypatch):
    from tensorfold.cuda.chat_template import ChatTemplate

    pack = Path(os.environ.get("QWEN4_MODELS", Path.home() / "models")) / "Qwen4-35B-A3B-EXL3-v2-16GB-mia"
    if not (pack / "tokenizer.json").is_file():
        pytest.skip(f"no {pack}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    view = qwen4_exp.text_dir(pack)
    assert (view / "chat_template.jinja").resolve().parent.name == "tokenizer-compat"
    prompt = ChatTemplate(view).render([{"role": "user", "content": "hi"}], tools=None, enable_thinking=False)
    assert "<|im_start|>user" in prompt


def test_the_family_app_reads_the_text_folder(tmp_path, monkeypatch):
    from tensorfold.cuda import server
    from tensorfold.families.qwen4_exp.cuda.app import FlashNextApp

    seen = []
    monkeypatch.setattr(server.App, "__init__", lambda self, engine, model_dir, served, **kw: seen.append(model_dir))
    monkeypatch.setattr("tensorfold.families.qwen4_exp.cuda.app.text_dir", lambda d: Path(d) / "view")
    assert qwen4_exp.CUDA_APP is FlashNextApp
    FlashNextApp(None, tmp_path, "qwen4-35b-a3b")
    assert seen == [tmp_path / "view"]


# --- RadixArk's layout through the real loader, on the CPU (the loader's two CUDA stream calls stubbed) ---

sys.path.insert(0, str(Path(__file__).parent / "cuda"))
from nvfp4_tiny import write  # noqa: E402


class _Event:
    def synchronize(self) -> None:
        pass


@pytest.fixture
def cpu_loader(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: type("S", (), {"record_event": _Event})())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    from tensorfold.families.qwen4_exp.cuda.weights import load

    return lambda d: load(d, device="cpu", mtp=True, draft_vocab=None)


@pytest.mark.parametrize("nk, nv", [(16, 48), (16, 32)])
def test_the_loader_reads_each_shapes_deltanet(tmp_path, cpu_loader, nk, nv):
    """The DeltaNet faces, conv and head vectors take the config's head counts: 16/48 Flash Next, 16/32 Qwen4."""

    d = write(tmp_path / "t", nk=nk, nv=nv, prefix="model.language_model.",
              model_type="qwen4_moe" if nv == 32 else "qwen4_exp")
    w = cpu_loader(d)
    g = w.layers[0].gdn
    conv, row = gdn.widths(nk, nv)
    assert g.proj.n == row and tuple(g.conv.shape) == (conv, 4)
    assert g.a_log.shape == (nv,) and g.dt_bias.shape == (nv,) and g.out.k == nv * gdn.DV
    assert w.layers[1].gdn is None and w.layers[1].attn is not None


def test_radixarks_layout_loads_with_its_fp8_table_and_mtp_head(tmp_path, cpu_loader):
    """model.language_model.* layers, top-level lm_head and mtp.*, BF16 MTP experts as one gate_up_proj stack, and
    the n-gram table as e4m3 rows with one F32 scale (``ngram_embedding.weight_scale``, shape [1])."""

    import numpy as np
    from safetensors import safe_open

    from tensorfold.cuda.nvfp4.format import e4m3
    from tensorfold.families.qwen4_exp.host_table import FP8Table

    d = write(tmp_path / "t", nk=16, nv=32, prefix="model.language_model.", ple_fp8=True, model_type="qwen4_moe")
    w = cpu_loader(d)
    assert w.cfg.quant == "modelopt" and w.mtp is not None
    assert getattr(w.mtp.layer.moe.experts, "kernel", "") == "nvfp4"          # the BF16 stack, packed to draft
    table = w.layers[1].ple.table.table                                      # ReadAhead around the table
    assert isinstance(table, FP8Table)
    ids = np.array([0, 3, table.rows - 1])
    got = table.gather(ids)
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    with safe_open(str(d / index[name]), framework="pt") as f:
        codes = f.get_tensor(name).view(torch.uint8).numpy()[ids]
    want = torch.from_numpy(e4m3(codes) * np.float32(0.0025)).to(torch.bfloat16).view(torch.int16).numpy()
    assert np.array_equal(got.view(np.int16), want)


@pytest.mark.parametrize("rows", [False, True], ids=["128x128", "1x64"])
def test_fp8_dense_layers_and_head_take_their_block_from_the_scale_shape(tmp_path, cpu_loader, rows):
    """Our Qwen4 requantization (QUANT.md C1) stores dense layers and the head as e4m3 with a scale a row and 64 inputs,
    [n, K/64]; Qwen's own block FP8 stores one per 128x128 block. The loader reads either from the shape alone, and
    each matrix keeps its stored scales a (row, 64 inputs) group."""

    from safetensors import safe_open

    from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear
    from tensorfold.families.qwen4_exp.cuda.weights import fp8_block

    d = write(tmp_path / "t", nk=16, nv=32, hidden=512, prefix="model.language_model.", model_type="qwen4_moe",
              fp8block=True, fp8rows=rows)
    w = cpu_loader(d)
    g = w.layers[0].gdn
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    for name, got in (("lm_head", w.head), ("model.language_model.layers.0.linear_attn.out_proj", g.out)):
        with safe_open(str(d / index[name + ".weight"]), framework="pt") as f:
            codes, scale = f.get_tensor(name + ".weight"), f.get_tensor(name + ".weight_scale_inv")
        n, k = codes.shape
        assert fp8_block(scale, n, k) == ((1, 64) if rows else (128, 128))
        assert isinstance(got, Fp8BlockLinear) and (got.n, got.k) == (n, k)
        want = scale if rows else scale.repeat_interleave(128, 0)[:n].repeat_interleave(2, 1)
        assert torch.equal(got.scale_rows(), want.float())
    assert w.head.lane
