"""Routed SwiGLU experts of an NVFP4 checkpoint on prompt chunks in the checkpoint's own math (W4A4).

Each prompt row is quantized to NVFP4 once (an e4m3 scale a 16 inputs under one global scale a layer), gate and up
run NVFP4 x NVFP4 on the block-scaled FP4 mma, their SwiGLU is quantized again for down, and down writes bf16 pair
rows as the W4A16 prompt kernel does. Replies change: a row's prompt state now carries 4-bit activation error, so
the switch stays off until a paired KL and the grown suite clear it (playbook 2.3, "4-bit activations in prefill").

The kernels port upstream TensorFold's ``zig/kernels/cuda/ck_experts.cu`` (Apache-2.0). The weights need their own
copy in the FP4 mma's fragment order, about the size of the routed experts again (16.9 GiB on Qwen4-35B-A3B).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

ENV = "TENSORFOLD_PROMPT_EXPERTS_W4A4"
MIN_ROWS_ENV = "TENSORFOLD_W4A4_MIN_ROWS"
KEEP_ENV = "TENSORFOLD_W4A4_KEEP_LAYERS"
MIN_ROWS = 2048           # Flux 1.3.3's threshold (PREFILL_MOE_W4A4 from 2,048 rows)
TILE_ITEM = 128           # pairs a plan item holds: the prompt kernel's rows a CTA (PM)
COLS = 128                # columns a CTA (PN)


@dataclass(frozen=True)
class Settings:
    on: bool = False
    min_rows: int = MIN_ROWS
    keep: frozenset[int] = frozenset()


_current = Settings()


def read() -> Settings:
    """The three variables, read once at startup; a value that does not parse stops the start.

    TENSORFOLD_PROMPT_EXPERTS_W4A4=1 turns the path on (unset, empty or 0: off). TENSORFOLD_W4A4_MIN_ROWS (default
    2,048) is the fewest rows a prompt pass needs to take it; shorter passes and decode windows keep W4A16.
    TENSORFOLD_W4A4_KEEP_LAYERS is a comma list of layer indexes that stay W4A16 and get no second copy. Flux 1.3.3
    keeps layers 2 and 3 at W4A8; the default here keeps none."""

    on = os.environ.get(ENV, "").strip()
    if on not in ("", "0", "1"):
        raise ValueError(f"{ENV}: 0 or 1, not {on!r}")
    rows = os.environ.get(MIN_ROWS_ENV, "").strip()
    if rows and (not rows.isdecimal() or int(rows) < 1):
        raise ValueError(f"{MIN_ROWS_ENV}: a row count above 0, not {rows!r}")
    keep = os.environ.get(KEEP_ENV, "").strip()
    parts = [p.strip() for p in keep.split(",")] if keep else []
    if any(not p.isdecimal() for p in parts):
        raise ValueError(f"{KEEP_ENV}: layer indexes separated by commas, not {keep!r}")
    return Settings(on == "1", int(rows) if rows else MIN_ROWS, frozenset(int(p) for p in parts))


def use(settings: Settings) -> Settings:
    """Install ``settings`` for the loader and the MoE dispatch; returns the previous ones."""

    global _current
    previous, _current = _current, settings
    return previous


def current() -> Settings:
    return _current


_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_of(name: str) -> int | None:
    """A main-model tensor's layer index, or None (the MTP head's tensors and anything outside ``layers.N``)."""

    if name.startswith("mtp.") or ".mtp." in name:
        return None
    found = _LAYER.search(name)
    return int(found.group(1)) if found else None


def wanted(name: str, settings: Settings | None = None) -> bool:
    """Whether the MoE or expert tensor ``name`` gets the W4A4 copy under ``settings`` (default: installed)."""

    s = _current if settings is None else settings
    layer = layer_of(name)
    return s.on and layer is not None and layer not in s.keep


_COPIED = re.compile(r"\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale)$")


def admission(transform, settings: Settings | None = None):
    """A weight transform for ``capacity.admit`` that also counts the W4A4 copy: each routed expert's NVFP4 words
    and block scales once more, in every layer that takes the path."""

    def counted(name: str, info: dict) -> tuple[int, int]:
        resident, staging = transform(name, info)
        if resident and _COPIED.search(name) and wanted(name, settings):
            from tensorfold.cuda.capacity import itemsize

            n = 1
            for d in info["shape"]:
                n *= int(d)
            resident += n * itemsize(info, name)
        return resident, staging
    return counted


def scratch_bytes(rows: int, slots: int, width: int, dims: int) -> int:
    """A pass's temporaries at ``rows`` rows: the rows' codes and scales, up's bf16 sums beside gate's (which reuse
    the act slots), and the SwiGLU's codes and scales."""

    pairs = rows * slots
    return rows * (dims // 2 + dims // 16) + pairs * width * 2 + pairs * (width // 2 + width // 16)


def pack_words(words: torch.Tensor) -> torch.Tensor:
    """NVFP4 bytes [E, N, K/2] (input 2j in byte j's low nibble) -> int32 [E, N/64, K/64, 8, 32, 2]: word h of lane
    (g, t) in n8 tile j of a 64-column tile's step holds column 8j + g's bytes 16h + 4t .. 16h + 4t + 3, upstream's
    ``tf_ck_pack4`` order (the FP4 mma's B fragment)."""

    e, n, k2 = words.shape
    if n % 64 or (2 * k2) % 64:
        raise ValueError(f"NVFP4 experts [{e}, {n}, {2 * k2}]: N and K must be multiples of 64")
    b = words.contiguous().view(torch.uint8).view(e, n // 64, 8, 8, 2 * k2 // 64, 2, 4, 4)   # [E, T, j, g, s, h, t, b]
    w = b.view(-1, 4).view(torch.int32).view(e, n // 64, 8, 8, 2 * k2 // 64, 2, 4)
    return w.permute(0, 1, 4, 2, 3, 6, 5).contiguous().view(e, n // 64, 2 * k2 // 64, 8, 32, 2)


def pack_scales(scales: torch.Tensor) -> torch.Tensor:
    """e4m3 scale bytes [E, N, K/16] -> uint8 [E, N/64, K/64, 64, 4]: a 64-column tile's step together, upstream's
    ``tf_ck_pack4_scales`` order."""

    e, n, k16 = scales.shape
    if n % 64 or k16 % 4:
        raise ValueError(f"NVFP4 expert scales [{e}, {n}, {k16}]: N a multiple of 64, K of 64")
    s = scales.contiguous().view(torch.uint8).view(e, n // 64, 64, k16 // 4, 4)
    return s.permute(0, 1, 3, 2, 4).contiguous()


def _f32(v) -> torch.Tensor:
    return torch.as_tensor(v, dtype=torch.float32).reshape(-1).cpu()


def global_scale(*input_scales) -> float:
    """The activation scale a layer's rows are quantized under: the largest of its experts' ``input_scale``
    (vLLM's convention), because a row's codes are made before its experts are known."""

    return float(torch.cat([_f32(s) for s in input_scales]).max())


def _inv(act: float) -> float:
    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(act, dtype=torch.float32))


@dataclass
class ExpertsCK:
    """One layer's routed experts in the FP4 mma's order: gate, up and down words and scales, an fp32 alpha an
    expert for each (input scale times ``weight_scale_2``), and the global scales rows and SwiGLUs quantize under."""

    gate: torch.Tensor
    gate_s: torch.Tensor
    up: torch.Tensor
    up_s: torch.Tensor
    down: torch.Tensor
    down_s: torch.Tensor
    alpha_gate: torch.Tensor
    alpha_up: torch.Tensor
    alpha_down: torch.Tensor
    g_in: float               # 1 / the rows' input scale
    g_act: float              # 1 / the SwiGLU's input scale
    width: int                # NI
    dims: int                 # D

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.gate, self.gate_s, self.up, self.up_s, self.down,
                                                          self.down_s))


def make(gate: tuple, up: tuple, down: tuple, inputs: tuple) -> ExpertsCK:
    """Each of gate, up, down: (words [E, N, K/2] uint8, e4m3 scales [E, N, K/16], ``weight_scale_2`` [E]);
    ``inputs``: the (gate, up, down) ``input_scale`` [E] each."""

    act_x, act_d = global_scale(inputs[0], inputs[1]), global_scale(inputs[2])
    dev = gate[0].device

    def alpha(act: float, s2) -> torch.Tensor:          # fp32 products, as checkpoint.alpha computes them
        return (torch.tensor(act, dtype=torch.float32) * _f32(s2)).to(dev).contiguous()

    return ExpertsCK(pack_words(gate[0]), pack_scales(gate[1]), pack_words(up[0]), pack_scales(up[1]),
                     pack_words(down[0]), pack_scales(down[1]), alpha(act_x, gate[2]), alpha(act_x, up[2]),
                     alpha(act_d, down[2]), _inv(act_x), _inv(act_d), int(gate[0].shape[1]), int(gate[0].shape[2]) * 2)


def takes(ck: ExpertsCK | None, rows: int, prompt_only: bool) -> bool:
    """Whether a call runs W4A4: the path on, a layer with the copy, a pass of prompt rows alone, at least the
    installed rows."""

    return _current.on and ck is not None and prompt_only and rows >= _current.min_rows


@lru_cache(maxsize=1)
def _ext():
    from tensorfold.cuda import precision
    from tensorfold.cuda.build import MIN_CAPABILITY, load

    here = Path(__file__).parent
    capability = tuple(torch.cuda.get_device_capability())
    return load(name="tensorfold_nvfp4_ck_experts_v1",
                sources=[str(here / "experts_ck.cpp"), str(here / "experts_ck.cu")],
                need=MIN_CAPABILITY, arch_specific=precision.own_math(capability)["nvfp4"],
                extra_include_paths=[str(here)], extra_cuda_cflags=["-O3"], verbose=False)


def run(x: torch.Tensor, ck: ExpertsCK, plan, act: torch.Tensor, y: torch.Tensor, rows: int, skip: int) -> None:
    """x [R, D] bf16 -> y [R * slots, D] bf16 for every routed pair of ``plan`` (routed with ``TILE_ITEM``); the
    pairs of expert ``skip`` (the shared slot, the plan's last) are left alone. ``act`` [R * slots, NI] bf16 holds
    gate's sums, so the shared slot's rows in it stay untouched too."""

    from tensorfold.cuda import experts as grouped

    ext, slots, dev = _ext(), plan.slots, x.device
    pairs, d, ni = rows * slots, ck.dims, ck.width
    codes = torch.empty((rows, d // 2), dtype=torch.uint8, device=dev)
    xs = torch.empty((rows, d // 16), dtype=torch.uint8, device=dev)
    ext.quant_rows(x[:rows], ck.g_in, codes, xs)
    items = grouped.max_items(pairs, plan.experts, TILE_ITEM)
    gate, up = act[:pairs], torch.empty((pairs, ni), dtype=torch.bfloat16, device=dev)
    for w, s, alpha, out in ((ck.gate, ck.gate_s, ck.alpha_gate, gate), (ck.up, ck.up_s, ck.alpha_up, up)):
        ext.experts(codes, xs, slots, w, s, alpha, d, ni, plan.items, plan.counts, plan.members, out, skip,
                    items * -(-ni // COLS))
    acodes = torch.empty((pairs, ni // 2), dtype=torch.uint8, device=dev)
    axs = torch.empty((pairs, ni // 16), dtype=torch.uint8, device=dev)
    ext.swiglu_quant(gate, up, pairs, slots, slots - 1, ck.g_act, acodes, axs)
    ext.experts(acodes, axs, 0, ck.down, ck.down_s, ck.alpha_down, ni, d, plan.items, plan.counts, plan.members,
                y[:pairs], skip, items * -(-d // COLS))
