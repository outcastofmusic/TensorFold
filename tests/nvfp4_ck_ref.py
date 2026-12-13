"""The W4A4 experts' test layer and a torch reference of its math, on any device (the GPU suites and the CPU check).

A layer's activation scales follow ModelOpt's calibration: input_scale = amax / (6 * 448) of what the projection
reads, so a block scale reaches e4m3's 448 only at the calibrated amax. The test rows are unit Gaussians (amax about 5
over 2,048 columns). Their SwiGLU, through experts of 0.02 Gaussian weights, reaches amax 9 at 256 rows. Until 13 Dec
the down scale was calibrated to amax 0.05: every SwiGLU block then sat at the 448 cap, its codes saturated at 6, and
the layer landed 0.92-0.95 from W4A16, which read as a kernel bug."""

from __future__ import annotations

import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
AMAX = (5.0, 5.0, 10.0)          # calibrated amax of gate's, up's and down's inputs on the test rows


def input_scales(experts: int, g: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(gate, up, down) input_scale [E] each: AMAX / (6 * 448), spread 0.5-1.5x across experts as calibration
    spreads them. The layer quantizes under the largest, so no expert's own scale clips the rows."""

    return tuple((a / 2688 * (0.5 + torch.rand(experts, generator=g, device=device))).float() for a in AMAX)


def e2m1(v: torch.Tensor) -> torch.Tensor:
    """nvfp4q::e2m1's magnitude, signed: nearest code with its tie rule, saturating at 6."""

    a = v.abs()
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=v.device)
    upper = torch.tensor([True, False, True, False, True, False, True], device=v.device)   # "<=" at even codes
    code = torch.zeros_like(a, dtype=torch.int64)
    for i in range(7):
        code += torch.where(upper[i], a > bounds[i], a >= bounds[i]).to(torch.int64)
    return torch.where(v < 0, -1.0, 1.0) * E2M1.to(v.device)[code]


def quant(x: torch.Tensor, g: float) -> torch.Tensor:
    """Rows as the kernel quantizes them under global scale g (1 / input_scale), back in fp32 without g."""

    f = x.float().view(x.shape[0], -1, 16)
    gt = torch.tensor(g, dtype=torch.float32)
    sf = (gt * (f.abs().amax(-1, keepdim=True) * (1.0 / 6.0))).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    mul = torch.where(sf != 0, gt / sf, torch.zeros_like(sf))
    return (e2m1(f * mul) * sf).view(x.shape)


def dense(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One expert's weight without weight_scale_2: e2m1 code x e4m3 block scale, fp32 [N, K]."""

    codes = torch.stack([words & 0xF, words >> 4], dim=-1).view(words.shape[0], -1).to(torch.int64)
    vals = torch.cat([E2M1, -E2M1]).to(words.device)[codes]
    return vals * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)


def _swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """bf16(bf16(silu(g)) * u) on bf16 g and u, as both paths round it."""

    g, u = g.to(torch.bfloat16).float(), u.to(torch.bfloat16).float()
    return ((g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float() * u).to(torch.bfloat16)


def expert_w4a4(x: torch.Tensor, gate: tuple, up: tuple, down: tuple, ck, e: int) -> torch.Tensor:
    """Expert ``e`` on rows x [R, D] in the W4A4 kernel's math (experts_ck): rows and SwiGLU in NVFP4. bf16 [R, D]."""

    xq = quant(x, ck.g_in)
    gs = (xq @ dense(gate[0][e], gate[1][e]).T) * ck.alpha_gate[e]
    us = (xq @ dense(up[0][e], up[1][e]).T) * ck.alpha_up[e]
    act = _swiglu(gs, us)
    return ((quant(act, ck.g_act) @ dense(down[0][e], down[1][e]).T) * ck.alpha_down[e]).to(torch.bfloat16)


def expert_w4a16(x: torch.Tensor, gate: tuple, up: tuple, down: tuple, e: int) -> torch.Tensor:
    """Expert ``e`` with bf16 activations on the same NVFP4 weights (code x block scale x weight_scale_2)."""

    w = [dense(t[0][e], t[1][e]) * t[2][e] for t in (gate, up, down)]
    act = _swiglu(x.float() @ w[0].T, x.float() @ w[1].T)
    return (act.float() @ w[2].T).to(torch.bfloat16)
