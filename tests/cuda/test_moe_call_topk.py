"""TENSORFOLD_MTP_MOE_TOPK, TENSORFOLD_MOE_TOPK_DECODE and TENSORFOLD_MOE_TOPK_MASS on the GPU.

A narrow call (8 experts a token on buffers sized for 16, ``state.narrow_moe``) gives a fresh 9-slot buffer's bits:
picks, weights and every slot's output, for decode (fp32 slots), decode windows on bf16 slots, short prompts and the
shared-memory tile, eagerly and replayed from a CUDA graph. Under a gate mass the kept picks are the fewest top picks
reaching it, with the k=16 call's picks, weights and outputs, and each dropped pick holds the row's first expert at
weight 0.

The whole model (the MTP layer at 8 under a k=16 trunk keeps greedy replies) is the qwen4-r2 G1 window's check.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from tensorfold.cuda import moe as moe_mod  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import nvfp4_moe  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.state import narrow_moe  # noqa: E402

DEV = "cuda"
E, D, NI = 32, 256, 128


def _layer():
    torch.manual_seed(5)

    def proj(n, k):
        return (torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEV),
                torch.randint(40, 60, (n, k // 16), dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn), 0.01)

    gate, up, down = ([proj(NI, D) for _ in range(E)], [proj(NI, D) for _ in range(E)],
                      [proj(D, NI) for _ in range(E)])
    shared = tuple((torch.randn(o, i) * 0.02).to(torch.bfloat16).to(DEV) for o, i in ((NI, D), (NI, D), (D, NI)))
    return nvfp4_moe.moe4_from_experts(gate, up, down, shared)


def _cfg(k, norm=8, mass=0.0):
    return SimpleNamespace(num_experts_per_tok=k, norm_k=norm, mass=mass, num_experts=E, moe_intermediate_size=NI,
                           hidden_size=D)


def _poison(buf):
    """Stale scratch as NaN: a slot the call does not write would show in the comparisons."""

    for t in (buf.act, buf.y, buf.wts):
        t.fill_(float("nan"))
    buf.pick.fill_(E - 1)


def _out(buf, rows):
    return buf.pick[:rows].clone(), buf.wts[:rows].clone(), buf.y[:rows].clone()


SHAPES = [(4, False, False), (4, False, True), (64, True, None), (1100, True, None)]   # rows, prefill, moe_prefill


def _buffers(rows, k, prefill, moe_prefill):
    return moe_mod.MoEBuffers(rows, _cfg(k), DEV, prefill=prefill if moe_prefill is None else moe_prefill)


@pytest.mark.parametrize("rows,prefill,moe_prefill", SHAPES)
def test_a_narrow_call_gives_a_fresh_9_slot_buffers_bits(rows, prefill, moe_prefill):
    ex = _layer()
    router = (torch.randn(E + 1, D, device=DEV) * 0.1).to(torch.bfloat16)
    x = (torch.randn(rows, D, device=DEV) * 0.5).to(torch.bfloat16)
    fresh = _buffers(rows, 8, prefill, moe_prefill)
    nvfp4_moe.moe(x, None, router, ex, fresh, _cfg(8), prompt_pass=prefill)
    wide = _buffers(rows, 16, prefill, moe_prefill)
    nvfp4_moe.moe(x, None, router, ex, wide, _cfg(16), prompt_pass=prefill)    # the wide call ran first, as served
    narrow = narrow_moe(wide, 8)
    assert narrow is narrow_moe(wide, 8) and narrow.y.data_ptr() == wide.y.data_ptr()
    _poison(narrow)
    nvfp4_moe.moe(x, None, router, ex, narrow, _cfg(8), prompt_pass=prefill)
    torch.cuda.synchronize()
    for a, b in zip(_out(fresh, rows), _out(narrow, rows)):
        assert torch.equal(a, b)


def test_a_narrow_decode_call_replays_from_a_graph():
    rows = 6
    ex = _layer()
    if getattr(ex, "capturable", True) is False:
        pytest.skip("these experts read their plan on the host")
    router = (torch.randn(E + 1, D, device=DEV) * 0.1).to(torch.bfloat16)
    x = (torch.randn(rows, D, device=DEV) * 0.5).to(torch.bfloat16)
    wide = _buffers(rows, 16, False, True)
    narrow = narrow_moe(wide, 8)
    nvfp4_moe.moe(x, None, router, ex, narrow, _cfg(8))                       # eager warm-up
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        nvfp4_moe.moe(x, None, router, ex, narrow, _cfg(8))
    x.copy_((torch.randn(rows, D, device=DEV) * 0.5).to(torch.bfloat16))
    _poison(narrow)
    g.replay()
    torch.cuda.synchronize()
    fresh = _buffers(rows, 8, False, True)
    nvfp4_moe.moe(x, None, router, ex, fresh, _cfg(8))
    torch.cuda.synchronize()
    for a, b in zip(_out(fresh, rows), _out(narrow, rows)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("rows,prefill,moe_prefill", SHAPES)
@pytest.mark.parametrize("mass", [0.3, 0.6, 0.9])
def test_a_gate_mass_keeps_the_fewest_picks_and_zeroes_the_rest(rows, prefill, moe_prefill, mass):
    ex = _layer()
    router = (torch.randn(E + 1, D, device=DEV) * 0.4).to(torch.bfloat16)
    x = (torch.randn(rows, D, device=DEV) * 0.5).to(torch.bfloat16)
    x[0] *= 0.02          # near-flat logits: row 0's top pick holds about 1/E of the mass, so every mass keeps several
    full = _buffers(rows, 16, prefill, moe_prefill)
    nvfp4_moe.moe(x, None, router, ex, full, _cfg(16), prompt_pass=prefill)
    p16, w16, y16 = _out(full, rows)
    logits = full.logits[:rows, :E].clone()
    cut = _buffers(rows, 16, prefill, moe_prefill)
    _poison(cut)
    nvfp4_moe.moe(x, None, router, ex, cut, _cfg(16, mass=mass), prompt_pass=prefill)
    torch.cuda.synchronize()
    p, w, y = _out(cut, rows)

    probs = torch.softmax(logits.double(), -1).gather(1, p16[:, :16].long())
    before = probs.cumsum(1) - probs                       # mass of the picks ranked above each one
    keep = (before < mass - 1e-5) | (torch.arange(16, device=DEV) == 0)
    edge = ((before - mass).abs() < 1e-5).any(1)           # fp32 and fp64 sums may disagree right at the threshold
    k = keep & ~edge[:, None]
    assert torch.equal(p[:, :16][k], p16[:, :16][k]) and torch.equal(w[:, :16][k], w16[:, :16][k])
    assert torch.equal(y[:, :16][k], y16[:, :16][k])
    drop = ~keep & ~edge[:, None]
    assert torch.equal(p[:, :16][drop], p16[:, :1].expand(-1, 16)[drop])
    assert bool((w[:, :16][drop] == 0).all()) and bool(torch.isfinite(y[:, :16]).all())
    assert torch.equal(p[:, 16], p16[:, 16]) and torch.equal(w[:, 16], w16[:, 16]) and torch.equal(y[:, 16], y16[:, 16])
    assert bool(drop.any()) and bool(k.sum(1).gt(1).any())             # both cases occur at each mass
