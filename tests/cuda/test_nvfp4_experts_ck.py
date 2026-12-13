"""W4A4 prompt experts (``cuda/nvfp4/experts_ck``) on Qwen4-35B-A3B's shapes (256 experts, top 8, D 2048, NI 512):
- gate and down against a torch emulation of the same math (rows quantized by nvfp4q's rules, codes x e4m3 scales,
  fp32 sums, alpha, bf16);
- a whole layer against the emulation and against today's W4A16 kernel, looser;
- every call that should keep W4A16 (flag off, a kept layer, a pass under the row threshold, decode rows sharing the
  call) gives today's bytes, and the shared slot's bytes never change.
The block-scaled FP4 mma needs compute capability 12.x."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("the block-scaled FP4 mma needs a 12.x GPU", allow_module_level=True)

from tensorfold.cuda import experts as grouped  # noqa: E402
from tensorfold.cuda import moe as moe_mod  # noqa: E402
from tensorfold.cuda.nvfp4 import experts as nvx  # noqa: E402
from tensorfold.cuda.nvfp4 import experts_ck as ck  # noqa: E402
import nvfp4_ck_ref as ref
from tensorfold.families.qwen4_exp.cuda import nvfp4_moe  # noqa: E402

E, D, NI, TOP = 256, 2048, 512, 8
SLOTS = TOP + 1
DEV = "cuda"
CFG = SimpleNamespace(num_experts_per_tok=TOP, num_experts=E, moe_intermediate_size=NI, hidden_size=D)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


@pytest.fixture(scope="module")
def layer():
    """Random bf16 experts quantized by ModelOpt's recipe, per-expert input scales around amax / (6 * 448) of unit
    rows, and the MoE4 with its W4A4 copy."""

    g = torch.Generator(device=DEV).manual_seed(0xC4)

    def weights(n, k):
        return (torch.randn((E, n, k), generator=g, device=DEV) * 0.02).to(torch.bfloat16)

    gate, up, down = (nvx.quantize(weights(NI, D)), nvx.quantize(weights(NI, D)), nvx.quantize(weights(D, NI)))
    inputs = ref.input_scales(E, g, DEV)          # calibrated: amax / (6 * 448) of what each reads
    shared = tuple((torch.randn(s, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
                   for s in ((NI, D), (NI, D), (D, NI)))
    m = nvfp4_moe.moe4_from_checkpoint(gate, up, down, shared)
    m.ck = ck.make(gate, up, down, inputs)
    router = (torch.randn((E + 1, D), generator=g, device=DEV) * 0.05).to(torch.bfloat16)
    yield SimpleNamespace(moe=m, gate=gate, up=up, down=down, router=router)
    torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def settings():
    previous = ck.use(ck.Settings(True, 2048))
    yield
    ck.use(previous)


def _rows(rows: int, seed: int) -> torch.Tensor:
    return torch.randn((rows, D), generator=torch.Generator(device=DEV).manual_seed(seed), device=DEV).to(torch.bfloat16)


def _e2m1(v: torch.Tensor) -> torch.Tensor:
    """nvfp4q::e2m1's magnitude, signed: nearest code with its tie rule, saturating at 6."""

    a = v.abs()
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=v.device)
    upper = torch.tensor([True, False, True, False, True, False, True], device=v.device)   # "<=" at even codes
    code = torch.zeros_like(a, dtype=torch.int64)
    for i in range(7):
        code += torch.where(upper[i], a > bounds[i], a >= bounds[i]).to(torch.int64)
    return torch.where(v < 0, -1.0, 1.0) * E2M1.to(v.device)[code]


def _quant(x: torch.Tensor, g: float) -> torch.Tensor:
    """Rows as the kernel quantizes them, back in fp32 without the global scale: code x e4m3 block scale."""

    f = x.float().view(x.shape[0], -1, 16)
    sf = (torch.tensor(g, dtype=torch.float32) * (f.abs().amax(-1, keepdim=True) * (1.0 / 6.0)))
    sf = sf.clamp(max=448.0).to(torch.float8_e4m3fn).float()
    mul = torch.where(sf != 0, torch.tensor(g, dtype=torch.float32) / sf, torch.zeros_like(sf))
    return (_e2m1(f * mul) * sf).view(x.shape)


def _dense(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One expert's weight without weight_scale_2: e2m1 code x e4m3 block scale, fp32 [N, K]."""

    codes = torch.stack([words & 0xF, words >> 4], dim=-1).view(words.shape[0], -1).to(torch.int64)
    vals = torch.cat([E2M1, -E2M1]).to(words.device)[codes]
    return vals * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)


def _plan(rows: int, seed: int) -> tuple[grouped.Plan, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    routed = torch.stack([torch.randperm(E, generator=gen)[:TOP] for _ in range(rows)])
    picks = torch.cat([routed, torch.full((rows, 1), E)], dim=1).to(torch.int32).to(DEV).contiguous()
    plan = grouped.Plan(rows, SLOTS, E + 1, DEV, prefill=True)
    grouped.route(picks, plan, ck.TILE_ITEM)
    return plan, picks


def _emulate(layer, x: torch.Tensor, picks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate [pairs, NI], y [pairs, D]) bf16 for the routed pairs, the shared slot's rows zero."""

    c = layer.moe.ck
    xq = _quant(x, c.g_in)
    rows = x.shape[0]
    gate = torch.zeros((rows * SLOTS, NI), dtype=torch.bfloat16, device=DEV)
    y = torch.zeros((rows * SLOTS, D), dtype=torch.bfloat16, device=DEV)
    for e in picks[:, :TOP].unique().tolist():
        r, s = (picks[:, :TOP] == e).nonzero(as_tuple=True)
        pairs = r * SLOTS + s
        gs = ((xq[r] @ _dense(layer.gate[0][e], layer.gate[1][e]).T) * c.alpha_gate[e]).to(torch.bfloat16)
        us = ((xq[r] @ _dense(layer.up[0][e], layer.up[1][e]).T) * c.alpha_up[e]).to(torch.bfloat16)
        g32 = gs.float()
        act = ((g32 / (1.0 + torch.exp(-g32))).to(torch.bfloat16).float() * us.float()).to(torch.bfloat16)
        gate[pairs] = gs
        y[pairs] = ((_quant(act, c.g_act) @ _dense(layer.down[0][e], layer.down[1][e]).T)
                    * c.alpha_down[e]).to(torch.bfloat16)
    return gate, y


def _routed(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1, SLOTS, t.shape[-1])[:, :TOP].float()


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize("rows", [129, 2048])
def test_a_layer_matches_the_emulated_w4a4_math(layer, rows):
    x = _rows(rows, rows)
    plan, picks = _plan(rows, rows)
    act = torch.zeros((rows * SLOTS, NI), dtype=torch.bfloat16, device=DEV)
    y = torch.zeros((rows * SLOTS, D), dtype=torch.bfloat16, device=DEV)
    ck.run(x, layer.moe.ck, plan, act, y, rows, E)
    gate, want = _emulate(layer, x, picks)
    # gate: only the fp32 summation order differs, so a bf16 ulp or two
    torch.testing.assert_close(_routed(act), _routed(gate), rtol=1.6e-2, atol=1e-3 * float(gate.float().abs().max()))
    # y: a SwiGLU one ulp apart can land on another e2m1 code, so the bound is on the whole layer
    assert _relative(_routed(y), _routed(want)) < 1e-2
    assert not y.view(rows, SLOTS, D)[:, TOP].any() and not act.view(rows, SLOTS, NI)[:, TOP].any()


def _moe(layer, x, *, with_copy=True, prompt_only=True):
    rows = x.shape[0]
    buf = moe_mod.MoEBuffers(rows, CFG, DEV, prefill=True)
    m = layer.moe if with_copy else nvfp4_moe.MoE4(layer.moe.routed_experts, layer.moe.shared)
    nvfp4_moe.moe(x, None, layer.router, m, buf, CFG, prompt_pass=True, prompt_only=prompt_only)
    return buf.y[:rows].clone()


def test_a_layer_stays_near_todays_w4a16_and_its_shared_slot_is_unchanged(layer):
    x = _rows(2048, 7)
    old, new = _moe(layer, x, with_copy=False), _moe(layer, x)
    assert torch.equal(old[:, TOP], new[:, TOP])
    # NVFP4 activations twice (rows, then the SwiGLU): 9.6% relative error each on Gaussian rows, 13.5% through the
    # SwiGLU's product, 0.163-0.165 for the layer in the reference math (nvfp4_ck_ref, test_nvfp4_experts_ck's CPU case)
    assert _relative(new[:, :TOP].float(), old[:, :TOP].float()) < 0.2


@pytest.mark.parametrize("case", ["off", "kept-layer", "short", "decode-shares"])
def test_every_call_that_keeps_w4a16_gives_todays_bytes(layer, case):
    x = _rows(2048 if case != "short" else 2047, 11)
    old = _moe(layer, x, with_copy=False)
    if case == "off":
        ck.use(ck.Settings())          # the path off, even on a layer that holds a copy
        got = _moe(layer, x)
    elif case == "kept-layer":
        got = _moe(layer, x, with_copy=False)
    elif case == "short":
        got = _moe(layer, x)
    else:
        got = _moe(layer, x, prompt_only=False)
    assert torch.equal(old, got)


@pytest.mark.parametrize("rows", [2048, 5000, 16384])
def test_a_16384_row_piece_buffer_takes_the_path_as_serving_calls_it(layer, rows):
    """The served call (forward.moe_block): the prompt buffers hold the widest piece, 16,384 rows, and a pass hands
    the first ``rows`` of them. On 12 Dec every such call died in the plan, so the window's W4A4 arm never ran."""

    x = _rows(rows, 3)
    out = {}
    for copy in (False, True):
        buf = moe_mod.MoEBuffers(16384, CFG, DEV, prefill=True)
        m = layer.moe if copy else nvfp4_moe.MoE4(layer.moe.routed_experts, layer.moe.shared)
        assert nvfp4_moe.moe(x, None, layer.router, m, buf, CFG, prompt_pass=True) is buf
        out[copy] = buf.y[:rows].clone()
        del buf
    old, new = out[False], out[True]
    assert torch.equal(old[:, TOP], new[:, TOP])
    assert not torch.equal(old[:, :TOP], new[:, :TOP])          # the W4A4 kernels wrote the routed slots
    assert torch.isfinite(new.float()).all()
    assert _relative(new[:, :TOP].float(), old[:, :TOP].float()) < 0.2
