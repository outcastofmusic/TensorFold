"""TENSORFOLD_MOE_TOPK on the GPU: the routing kernel's bits, and the NVFP4 and EXL3 routed paths at 16 experts a token.

Always: ``_topk_rows`` with the norm stated (KNORM = TOPK) gives the default launch's bits. Under token_alpha at k=16
the first 8 picks, their weights and the shared slot are k=8's bits, and every weight is within bf16 rounding of
p_i / sum of the top 8. A small NVFP4 layer through ``nvfp4_moe.moe`` (decode, short-prompt and tile buffers) keeps
k=8's picks, weights and slot outputs in its first 8 slots at k=16.

With ``TENSORFOLD_QWEN4_EXL3=<Qwen4-35B-A3B EXL3 pack>`` also: one real layer's routed experts at 17 slots over the
window ``moe_window(17)`` (3,840 rows, the scan grouping) give the 9-slot call's bits in the slots they share.

The whole model at TENSORFOLD_MOE_TOPK=8 against unset is the topk16 window's golden check (tools/qwen4_golden.py).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from tensorfold.cuda import moe as moe_mod  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import exl3_mm, nvfp4_moe  # noqa: E402

DEV = "cuda"
EXL3 = os.environ.get("TENSORFOLD_QWEN4_EXL3", "")


def _logits(rows: int, experts: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(rows, experts + 1, generator=g) * 2.0
    out[3, 10:14] = out[3].max() + 1.0          # tied maxima
    out[5, :] = 0.0
    return out.to(DEV)


def _select(logits, k, experts, norm=None, default=False):
    rows = logits.shape[0]
    buf = SimpleNamespace(pick=torch.zeros(rows, k + 1, dtype=torch.int32, device=DEV),
                          wts=torch.zeros(rows, k + 1, device=DEV))
    if default:
        moe_mod.select_rows(logits, buf, k, experts)
    else:
        moe_mod.select_rows(logits, buf, k, experts, norm)
    return buf.pick, buf.wts


@pytest.mark.parametrize("experts,k", [(256, 8), (512, 10)])
def test_a_stated_norm_of_k_is_the_default_launch(experts, k):
    logits = _logits(301, experts, 1)
    p, w = _select(logits, k, experts, default=True)
    q, v = _select(logits, k, experts, k)
    assert torch.equal(p, q) and torch.equal(w, v)


@pytest.mark.parametrize("experts,trained", [(256, 8), (512, 10)])
def test_token_alpha_keeps_the_trained_picks_bits_and_follows_the_rule(experts, trained):
    logits = _logits(301, experts, 2)
    p8, w8 = _select(logits, trained, experts, default=True)
    p16, w16 = _select(logits, 16, experts, trained)
    assert torch.equal(p16[:, :trained], p8[:, :trained])
    assert torch.equal(w16[:, :trained], w8[:, :trained])
    assert torch.equal(p16[:, 16], p8[:, trained]) and torch.equal(w16[:, 16], w8[:, trained])
    p = torch.softmax(logits[:, :experts].double(), -1)
    top = p.sort(-1, descending=True).values
    want = p.gather(1, p16[:, :16].long()) / top[:, :trained].sum(-1, keepdim=True)
    assert float(((w16[:, :16].double() - want).abs() / want).max()) <= 2 ** -8
    # SGLang PR 57197's form: the renormalized top 16 times mass16 / mass_trained
    _, r16 = _select(logits, 16, experts)
    pr = r16[:, :16].double() * top[:, :16].sum(-1, keepdim=True) / top[:, :trained].sum(-1, keepdim=True)
    assert float(((w16[:, :16].double() - pr).abs() / pr).max()) <= 2 ** -7


def _layer(e: int, d: int, ni: int):
    torch.manual_seed(5)

    def proj(n, k):
        return (torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEV),
                torch.randint(40, 60, (n, k // 16), dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn), 0.01)

    gate, up, down = ([proj(ni, d) for _ in range(e)], [proj(ni, d) for _ in range(e)],
                      [proj(d, ni) for _ in range(e)])
    shared = tuple((torch.randn(o, i) * 0.02).to(torch.bfloat16).to(DEV) for o, i in ((ni, d), (ni, d), (d, ni)))
    return nvfp4_moe.moe4_from_experts(gate, up, down, shared)


@pytest.mark.parametrize("rows,prefill", [(4, False), (64, True), (1100, True)])
def test_nvfp4_moe_at_16_keeps_the_8_slot_bits(rows, prefill):
    """1,100 prompt rows take the shared-memory tile (``nvx.TILE_ROWS`` 1,024), 64 the 16-pair kernel."""

    e, d, ni = 32, 256, 128
    ex = _layer(e, d, ni)
    router = (torch.randn(e + 1, d, device=DEV) * 0.1).to(torch.bfloat16)
    x = (torch.randn(rows, d, device=DEV) * 0.5).to(torch.bfloat16)

    def run(cfg):
        buf = moe_mod.MoEBuffers(rows, cfg, DEV, prefill=prefill)
        nvfp4_moe.moe(x, None, router, ex, buf, cfg, prompt_pass=prefill)
        torch.cuda.synchronize()
        return buf.pick[:rows].clone(), buf.wts[:rows].clone(), buf.y[:rows].clone()

    shape = dict(num_experts=e, moe_intermediate_size=ni, hidden_size=d)
    p8, w8, y8 = run(SimpleNamespace(num_experts_per_tok=8, **shape))                 # a config without norm_k
    q8, v8, z8 = run(SimpleNamespace(num_experts_per_tok=8, norm_k=8, **shape))
    assert torch.equal(p8, q8) and torch.equal(w8, v8) and torch.equal(y8, z8)
    p16, w16, y16 = run(SimpleNamespace(num_experts_per_tok=16, norm_k=8, **shape))
    assert torch.equal(p16[:, :8], p8[:, :8]) and torch.equal(w16[:, :8], w8[:, :8])
    assert torch.equal(y16[:, :8], y8[:, :8])
    assert torch.equal(y16[:, 16], y8[:, 8]) and torch.equal(w16[:, 16], w8[:, 8])
    assert bool((p16[:, :16].sort(1).values.diff(dim=1) > 0).all()) and bool((p16[:, :16] < e).all())   # 16 distinct


@pytest.mark.skipif(not EXL3 or not Path(EXL3).is_dir(), reason="set TENSORFOLD_QWEN4_EXL3 to a Qwen4 EXL3 pack")
def test_exl3_routed_window_at_17_slots_keeps_the_9_slot_bits():
    from tensorfold.cuda.exl3.experts import Scratch, routed
    from tensorfold.families.qwen4_exp.cuda import exl3, exl3_pack

    exl3_mm.use(exl3_mm.Switches())
    window = exl3_mm.moe_window(17)
    assert window == 3840
    pk = exl3_pack.Pack(EXL3)
    name = "model.language_model.layers.5.mlp"
    ex = exl3.expert_table(pk, name + ".experts", 256, name + ".shared_expert", DEV)
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(window, 2048, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
    pick = torch.stack([torch.randperm(256, generator=g)[:16] for _ in range(window)]).to(torch.int32)
    shared = torch.full((window, 1), 256, dtype=torch.int32)
    p16 = torch.cat([pick, shared], 1).to(DEV).contiguous()
    p8 = torch.cat([pick[:, :8], shared], 1).to(DEV).contiguous()
    for rows in (4, window):                    # a decode window, and the prompt window on the scan grouping
        s16 = Scratch(ex, window, 17, device=DEV)
        y16 = routed(x[:rows], p16[:rows], None, ex, s16, None, rows).view(rows, 17, 2048).clone()
        del s16
        s8 = Scratch(ex, window, 9, device=DEV)
        y8 = routed(x[:rows], p8[:rows], None, ex, s8, None, rows).view(rows, 9, 2048).clone()
        del s8
        assert torch.equal(y16[:, :8], y8[:, :8]), rows
        assert torch.isfinite(y16[:, 8:16]).all() and float(y16[:, 8:16].abs().amax()) > 0, rows
