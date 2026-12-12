"""The W4A4 prompt experts' host side: the three variables, which layers and calls take the path, the bytes admission
counts, and the weight packing against upstream TensorFold's ck_experts.cu index formulas (tf_ck_pack4,
tf_ck_pack4_scales)."""

from __future__ import annotations

import pytest
import torch

from tensorfold.cuda.nvfp4 import experts_ck as ck

ALL = (ck.ENV, ck.MIN_ROWS_ENV, ck.KEEP_ENV)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ALL:
        monkeypatch.delenv(name, raising=False)
    previous = ck.use(ck.Settings())
    yield
    ck.use(previous)


def test_unset_reads_off_at_flux_rows_with_no_layer_kept():
    assert ck.read() == ck.Settings(False, 2048, frozenset())


def test_each_variable_parses(monkeypatch):
    monkeypatch.setenv(ck.ENV, "1")
    monkeypatch.setenv(ck.MIN_ROWS_ENV, "3072")
    monkeypatch.setenv(ck.KEEP_ENV, " 2, 3 ")
    assert ck.read() == ck.Settings(True, 3072, frozenset({2, 3}))
    monkeypatch.setenv(ck.ENV, "0")
    assert not ck.read().on


@pytest.mark.parametrize("name,value", [(ck.ENV, "yes"), (ck.ENV, "2"), (ck.MIN_ROWS_ENV, "0"),
                                        (ck.MIN_ROWS_ENV, "2k"), (ck.KEEP_ENV, "2;3"), (ck.KEEP_ENV, "2,,3"),
                                        (ck.KEEP_ENV, "-1")])
def test_a_bad_value_stops_the_start(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        ck.read()


def test_main_layers_take_the_copy_and_the_mtp_head_and_kept_layers_do_not():
    on = ck.Settings(True, 2048, frozenset({2, 3}))
    assert ck.layer_of("model.language_model.layers.12.mlp.experts.0.gate_proj.weight") == 12
    assert ck.wanted("model.language_model.layers.12.mlp.", on)
    assert ck.wanted("language_model.model.layers.0.mlp.", on)
    assert not ck.wanted("model.language_model.layers.2.mlp.", on)
    assert not ck.wanted("mtp.layers.0.mlp.", on)
    assert not ck.wanted("model.language_model.layers.12.mlp.", ck.Settings())


def test_only_long_prompt_passes_with_a_copy_take_the_path():
    ck.use(ck.Settings(True, 2048))
    layer = object()
    assert ck.takes(layer, 2048, True)
    assert not ck.takes(layer, 2047, True)                   # a short piece or a decode window: W4A16
    assert not ck.takes(layer, 4096, False)                  # decode rows share the call (compute_mixed)
    assert not ck.takes(None, 4096, True)                    # a kept layer: no copy
    ck.use(ck.Settings())
    assert not ck.takes(layer, 4096, True)                   # the path off


def _plain(name, info):
    n = 1
    for d in info["shape"]:
        n *= d
    return n * {"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}[info["dtype"]], 0


TENSORS = {
    "model.language_model.layers.4.mlp.experts.7.gate_proj.weight": {"dtype": "U8", "shape": [512, 1024]},
    "model.language_model.layers.4.mlp.experts.7.gate_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [512, 128]},
    "model.language_model.layers.4.mlp.experts.7.down_proj.weight": {"dtype": "U8", "shape": [2048, 256]},
    "model.language_model.layers.4.mlp.experts.7.up_proj.input_scale": {"dtype": "F32", "shape": []},
    "model.language_model.layers.4.mlp.experts.7.up_proj.weight_scale_2": {"dtype": "F32", "shape": []},
    "model.language_model.layers.4.mlp.shared_expert.gate_proj.weight": {"dtype": "BF16", "shape": [512, 2048]},
    "model.language_model.layers.2.mlp.experts.7.gate_proj.weight": {"dtype": "U8", "shape": [512, 1024]},
    "mtp.layers.0.mlp.experts.7.gate_proj.weight": {"dtype": "U8", "shape": [512, 1024]},
}
DOUBLED = {"model.language_model.layers.4.mlp.experts.7.gate_proj.weight",
           "model.language_model.layers.4.mlp.experts.7.gate_proj.weight_scale",
           "model.language_model.layers.4.mlp.experts.7.down_proj.weight"}


def test_admission_counts_the_copy_of_routed_words_and_block_scales_only():
    counted = ck.admission(_plain, ck.Settings(True, 2048, frozenset({2})))
    for name, info in TENSORS.items():
        plain = _plain(name, info)[0]
        assert counted(name, info) == ((2 if name in DOUBLED else 1) * plain, 0), name
    off = ck.admission(_plain, ck.Settings())
    assert all(off(name, info) == _plain(name, info) for name, info in TENSORS.items())


def test_the_copy_is_the_routed_experts_size_again_on_qwen4():
    # 40 layers x 256 experts x (gate, up, down) of 512 x 2048 FP4 inputs, plus an e4m3 scale a 16
    per_matrix = 512 * 2048 // 2 + 512 * 2048 // 16
    assert round(40 * 256 * 3 * per_matrix / 2**30, 2) == 16.88


def test_scratch_counts_rows_codes_both_sums_and_the_swiglu_codes():
    rows, slots, ni, d = 16384, 9, 512, 2048
    want = rows * (d // 2 + d // 16) + rows * slots * ni * 2 + rows * slots * (ni // 2 + ni // 16)
    assert ck.scratch_bytes(rows, slots, ni, d) == want
    assert round(want / 2**30, 3) == 0.198


def _upstream_words(src: torch.Tensor) -> torch.Tensor:
    """tf_ck_pack4 as written: dst[((e * (n/64) + tile) * KG + step) * 8 + j][lane][0/1] = the u32 at
    src[e][tile * 64 + 8j + lane / 4][step * 32 + 4t] and [.. + 16 + 4t]."""

    e_, n, k2 = src.shape
    kg = 2 * k2 // 64
    dst = torch.empty((e_, n // 64, kg, 8, 32, 2), dtype=torch.int32)
    raw = src.contiguous()
    for e in range(e_):
        for tile in range(n // 64):
            for step in range(kg):
                for j in range(8):
                    for lane in range(32):
                        col, t = tile * 64 + j * 8 + (lane >> 2), lane & 3
                        row = raw[e, col, step * 32:step * 32 + 32]
                        dst[e, tile, step, j, lane, 0] = row[4 * t:4 * t + 4].view(torch.int32)[0]
                        dst[e, tile, step, j, lane, 1] = row[16 + 4 * t:16 + 4 * t + 4].view(torch.int32)[0]
    return dst


def _upstream_scales(src: torch.Tensor) -> torch.Tensor:
    """tf_ck_pack4_scales as written: dst[i], i = (((e * (n/64) + tile) * KG + g) * 64 + c) * 4 + q, from
    src[e][tile * 64 + c][g * 4 + q]."""

    e_, n, k16 = src.shape
    kg = k16 // 4
    flat = src.contiguous().view(-1)
    dst = torch.empty(e_ * n * k16, dtype=torch.uint8)
    for i in range(dst.numel()):
        q, c, tg = i % 4, (i // 4) % 64, i // 256
        g, te = tg % kg, tg // kg
        tile, e = te % (n // 64), te // (n // 64)
        dst[i] = flat[(e * n + tile * 64 + c) * k16 + g * 4 + q]
    return dst.view(e_, n // 64, kg, 64, 4)


def test_words_pack_in_upstreams_fragment_order():
    g = torch.Generator().manual_seed(4)
    words = torch.randint(0, 256, (2, 128, 64), dtype=torch.uint8, generator=g)   # 2 experts, N 128, K 128
    assert torch.equal(ck.pack_words(words), _upstream_words(words))


def test_scales_pack_in_upstreams_tile_order():
    g = torch.Generator().manual_seed(5)
    scales = torch.randint(0, 256, (2, 128, 8), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    assert torch.equal(ck.pack_scales(scales), _upstream_scales(scales.view(torch.uint8)))


def test_shapes_off_the_64_grid_are_refused():
    with pytest.raises(ValueError, match="multiples of 64"):
        ck.pack_words(torch.zeros((1, 96, 64), dtype=torch.uint8))
    with pytest.raises(ValueError, match="multiple of 64"):
        ck.pack_scales(torch.zeros((1, 64, 6), dtype=torch.uint8))


def test_rows_quantize_under_the_largest_input_scale_and_alpha_is_its_fp32_product():
    e, n, k = 2, 64, 128
    words = torch.zeros((e, n, k // 2), dtype=torch.uint8)
    scales = torch.zeros((e, n, k // 16), dtype=torch.uint8)
    s2 = torch.tensor([3e-4, 7e-4], dtype=torch.float32)
    down = (torch.zeros((e, k, n // 2), dtype=torch.uint8), torch.zeros((e, k, n // 16), dtype=torch.uint8), s2)
    inputs = (torch.tensor([0.002, 0.003]), torch.tensor([0.0025, 0.001]), torch.tensor([0.01, 0.04]))
    made = ck.make((words, scales, s2), (words, scales, s2), down, inputs)
    act = torch.tensor(0.003, dtype=torch.float32)
    assert made.g_in == float(torch.tensor(1.0) / act)
    assert torch.equal(made.alpha_gate, act * s2) and torch.equal(made.alpha_up, act * s2)
    assert torch.equal(made.alpha_down, torch.tensor(0.04, dtype=torch.float32) * s2)
    assert made.g_act == float(torch.tensor(1.0) / torch.tensor(0.04, dtype=torch.float32))
    assert (made.width, made.dims) == (n, k)
    assert made.nbytes() == 2 * (e * n * k // 2 + e * n * k // 16) + (e * k * n // 2 + e * k * n // 16)


def _plan_items() -> set[int]:
    """The item sizes the grouped plan's binding (experts.cpp ``plan``) accepts."""

    import re
    from pathlib import Path

    from tensorfold.cuda import experts as grouped

    source = (Path(grouped.__file__).parent / "experts.cpp").read_text()
    body = source[source.index("void plan("):]
    body = body[:body.index("\n}\n")]
    return {int(n) for n in re.findall(r"tile == (\d+)", body)}


def test_the_plan_takes_every_item_size_its_consumers_route_with():
    """12 Dec prefill window: the binding took 16 and 64 pairs an item, so every W4A4 pass (128) died in route with
    "items hold 16 pairs (decode) or 64 (prefill)". The CPU tests never reached the binding."""

    from tensorfold.cuda import experts as grouped
    from tensorfold.cuda.nvfp4 import experts as nvx

    wanted = {grouped.TILE, grouped.PREFILL_TILE, nvx.PREFILL_TILE, nvx.TILE_ITEM, ck.TILE_ITEM}
    assert wanted <= _plan_items()
