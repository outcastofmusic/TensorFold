"""Flash Next's NVFP4 MoE: routed experts on the grouped NVFP4 kernel, the bf16 shared expert on the FP4 tables."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tensorfold.cuda.nvfp4 import experts as nvx
from tensorfold.cuda.nvfp4 import experts_ck

from . import nvfp4, shared_stream

def tiled(rows: int, prompt: bool) -> bool:
    """Whether gate/up and down run the shared-memory tile kernel: prompt buffers of at least ``nvx.TILE_ROWS`` rows.

    Prompt chunks of 1,024+ rows took 4k 1.125x, 16k 1.113x and 32k 1.111x prefill with replies identical
    (tf-runs/gpu-tile); TF_FLASHNEXT_PROMPT_EXPERT_TILE turned it off, or on for gate/up alone, until 25 Oct. The
    16-pair kernel keeps decode windows and shorter chunks, with the same bits."""

    return prompt and rows >= nvx.TILE_ROWS


@dataclass
class Expert4:
    """One expert: gate/up rows in one grid (gate rows first), and the down grid."""

    gu: nvfp4.FP4         # [2*NI, K]
    down: nvfp4.FP4       # [K, NI]


@dataclass
class MoE4:
    """One layer's experts: the routed ones as grouped NVFP4 blocks, the shared one as bf16 tables."""

    routed_experts: nvx.Experts4
    shared: Expert4
    kernel: str = "nvfp4"
    ck: experts_ck.ExpertsCK | None = None    # the W4A4 copy for long prompt passes (TENSORFOLD_PROMPT_EXPERTS_W4A4)

    capturable = True     # the plan stays on the device

    @property
    def routed(self) -> int:
        return self.routed_experts.count

    @property
    def count(self) -> int:
        return self.routed + 1

    @property
    def width(self) -> int:
        return self.routed_experts.width                     # NI: a gate row's inputs, down's outputs

    @property
    def dims(self) -> int:
        return self.routed_experts.dims                      # D: x's inputs, down's outputs

    def nbytes(self) -> int:
        return (self.routed_experts.nbytes() + self.shared.gu.nbytes() + self.shared.down.nbytes()
                + (self.ck.nbytes() if self.ck is not None else 0))

    def shared_act(self, x: torch.Tensor, prompt: bool = False) -> torch.Tensor:
        """x [R, D] bf16 -> the shared expert's SwiGLU [R, NI] bf16, bf16(bf16(silu(g)) * u) on bf16 g and u."""

        g = _shared(self.shared.gu, x, prompt, False)
        gate, up = g[:, :self.width].to(torch.float32), g[:, self.width:].to(torch.float32)
        return ((gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16).to(torch.float32) * up).to(torch.bfloat16)


def _shared(lin, x: torch.Tensor, prompt: bool, f32: bool) -> torch.Tensor:
    """The shared expert's matmul: bf16 weights on the FP4 kernel's exact tables, MXFP8 ones on the lane matmul."""

    if isinstance(lin, nvfp4.FP4):
        return nvfp4.matmul(x, lin, f32=f32)
    return lin.prefill(x) if prompt else lin(x)


def expert4_from_bf16(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> Expert4:
    """The shared expert from bf16 weights (torch linear layout [out, in]): identity-scaled FP4 tables."""

    gu = nvfp4.fp4_from_bf16(torch.cat([gate, up], dim=0).contiguous())
    return Expert4(gu, nvfp4.fp4_from_bf16(down.contiguous()))


def moe4_from_checkpoint(gate: tuple, up: tuple, down: tuple,
                         shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> MoE4:
    """A layer from stacked checkpoint arrays (words, e4m3 scales, per-expert scales) and the bf16 shared expert."""

    return MoE4(nvx.make(gate, up, down), shared if isinstance(shared, Expert4) else expert4_from_bf16(*shared))


def moe4_from_bf16(gate_up: torch.Tensor, down: torch.Tensor,
                   shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> MoE4:
    """The MTP layer's bf16 experts (gate_up [E, 2NI, K], down [E, K, NI]) in NVFP4: they only draft."""

    ni = gate_up.shape[1] // 2
    gate, up = nvx.quantize(gate_up[:, :ni]), nvx.quantize(gate_up[:, ni:])
    return MoE4(nvx.make(gate, up, nvx.quantize(down)),
                shared if isinstance(shared, Expert4) else expert4_from_bf16(*shared))


def moe4_from_experts(gate: list, up: list, down: list, shared: tuple) -> MoE4:
    """Per-expert FP4 triples and the bf16 shared expert -> a layer (the test path)."""

    def stack(items):
        return (torch.stack([t[0] for t in items]), torch.stack([t[1].view(torch.uint8) for t in items]),
                torch.stack([torch.as_tensor(t[2], dtype=torch.float32).reshape(()) for t in items]).to(
                    items[0][0].device))

    return moe4_from_checkpoint(stack(gate), stack(up), stack(down), shared)


def moe(x: torch.Tensor, xs: torch.Tensor, router_rows: torch.Tensor, ex: MoE4, buf, cfg, *,
        prompt_pass: bool = False, prompt_only: bool = True) -> None:
    """Route rows x [R, D] and run their experts into buf (the shared ``moe`` contract); ``xs`` unused: no biases.

    Buffers of bf16 slots, a prompt's and a decode window's (``moe_prefill``), run the shared expert on the prompt
    GEMM. On FP4-Local (GB10, 18 Oct) its 16-row tile gave decode windows 1.059x with the old replies' bytes. The
    lane matmul gave 1.064x with replies that differ, and TF_FP4_SHARED_DECODE=qmmf chose it until 25 Oct.

    With TF_FLASHNEXT_SHARED_STREAM the shared expert runs on a second stream beside the router and the routed
    experts (``shared_stream``; ``prompt_pass``: a prompt chunk's buffers, which mode 1 keeps on one stream)."""

    from tensorfold.cuda import moe as moe_mod

    rows, top_k = x.shape[0], int(cfg.num_experts_per_tok)
    prompt = buf.y.dtype != torch.float32                  # bf16 slots: a prompt's, or a decode window's moe_prefill
    tile = tiled(rows, prompt)
    w4a4 = prompt and experts_ck.takes(ex.ck, rows, prompt_only)
    side = shared_stream.side(x.device, prompt_pass)
    if side is not None:            # slot top_k of act and y, which the routed kernels skip, written on the side
        with torch.cuda.stream(side.fork()):
            buf.act[:rows, top_k] = ex.shared_act(x, prompt)
            buf.y[:rows, top_k] = _shared(ex.shared.down, buf.act[:rows, top_k], prompt, not prompt)
    moe_mod.router(x, router_rows, buf.logits[:rows])
    moe_mod.select(buf.logits[:rows], buf, top_k, ex.routed,
                   experts_ck.TILE_ITEM if w4a4 else nvx.TILE_ITEM if tile else nvx.PREFILL_TILE,
                   norm_k=getattr(cfg, "norm_k", None), mass=getattr(cfg, "mass", 0.0))
    if w4a4:
        experts_ck.run(x, ex.ck, buf.plan, buf.act.view(-1, ex.width), buf.y.view(-1, ex.dims), rows, ex.routed)
        if side is None:
            buf.act[:rows, top_k] = ex.shared_act(x, prompt)
    else:
        nvx.gate_up(x, ex.routed_experts, buf.plan, buf.act.view(-1, ex.width), rows, skip=ex.routed, tile=tile)
        if side is None:
            buf.act[:rows, top_k] = ex.shared_act(x, prompt)
        nvx.down(buf.act.view(-1, ex.width), ex.routed_experts, buf.plan, buf.y.view(-1, ex.dims), rows,
                 skip=ex.routed, tile=tile)
    if side is None:
        buf.y[:rows, top_k] = _shared(ex.shared.down, buf.act[:rows, top_k], prompt, not prompt)
    else:
        side.join()                                        # buf.y whole before the write-back reads it
    return buf
