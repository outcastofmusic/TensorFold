"""The prompt indexer's scores and selection on prompt chunks: ``qsa_scores.cu`` for `_scores`' bits, and the tiled select from 8,192 blocks.

Served on prompt chunks: 4k 1.001x, 32k 1.034x and 131k 1.038x prefill, replies identical (tf-runs/gpu-qsa).
TF_FLASHNEXT_QSA=torch kept the Triton launches on them until 25 Oct. Decode windows and indexers of other shapes keep
the Triton kernels.

The kernel and the tiled-select threshold are ported from MiaAI-Lab's Qwen3.8 Flash Next recipe, patch 0002
(``fn_qsa_scores.cu``) and patch 0005 (``qsa_tiles_from``), MIT licence, Copyright (c) 2026 MiaAI-Lab; both build on
the TensorFold contributors' ``attention._scores`` and ``attention._select_tiles``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

HEADS, DIM = 4, 128          # the index heads and head dim qsa_scores.cu is written for (both shipped checkpoints)
TILES_FROM = 8192            # prompt rows with this many blocks (32,768 keys) or more run ``_select_tiles``
FUSED_ENV, FUSED_FROM_ENV = "TENSORFOLD_QSA_FUSED_TOPK", "TENSORFOLD_QSA_FUSED_FROM"
FUSED_BLOCKS = 10752         # Flux's crossover (43,008 keys); tools/bench_qsa_select.py on GB10, 12 Dec: fused 0.87x
                             # at 8,192 blocks, 1.12x at 16,384, 1.54x at 65,536
GROUP = 8                    # blocks one group maximum covers
CAP_GROUPS = 1024            # candidate groups the fused select gathers into registers; a row with more runs the tiles
MOST_GROUPS = 32768          # groups the fused select's first stage holds in registers (attention.SELECT_REGS)


def fused_from() -> int:
    """The block count from which a prompt scratch runs the fused select, or 0 when it is off.

    On by default since 13 Dec (unset, empty or 1: on; 0: off), and TENSORFOLD_QSA_FUSED_FROM moves the
    threshold from FUSED_BLOCKS. qsa_scores.cu then also writes each row's maximum key over every GROUP blocks, and
    ``attention._select_fused`` cuts the rows' groups first and lists blocks from the surviving groups only. It
    lists the unfused select's blocks (tests/test_qsa_fused.py proves the rule, and
    tests/cuda/test_qsa_fused_kernels.py the bytes), so replies stay the same. Any other value stops the start.
    Served on C1 at 16,384-row pieces (tf-runs/qwen4-1211/prefill, 12 Dec): cold prefill 1.007x at 8K, 1.001x at 32K,
    1.025x at 128K and 1.062x at 258K, greedy replies 16/16 equal."""

    on = os.environ.get(FUSED_ENV, "").strip()
    if on not in ("", "0", "1"):
        raise ValueError(f"{FUSED_ENV}: 0 or 1, not {on!r}")
    value = os.environ.get(FUSED_FROM_ENV, "").strip()
    if value and (not value.isdecimal() or int(value) < 1):
        raise ValueError(f"{FUSED_FROM_ENV}: a block count above 0, not {value!r}")
    return (int(value) if value else FUSED_BLOCKS) if on != "0" else 0


FUSED_FROM = fused_from()    # read once at import: every prompt block of every attention layer asks


def groups(blocks: int) -> int:
    """Group maxima a row of ``blocks`` blocks holds."""

    return -(-blocks // GROUP)


def group_bytes(rows: int, blocks: int, fast: bool = True) -> int:
    """The group maxima a prompt scratch of ``rows`` rows holds while the fused select is on: int32 words."""

    return rows * groups(blocks) * 4 if fast and FUSED_FROM and blocks >= FUSED_FROM else 0


def fused(blocks: int, fast: bool, has_groups: bool) -> bool:
    """Whether a launch over ``blocks`` blocks scores with group maxima and runs ``_select_fused``: a fast scratch
    holding groups, from FUSED_FROM blocks, while the groups fit the first stage's registers."""

    return fast and has_groups and bool(FUSED_FROM) and FUSED_FROM <= blocks and groups(blocks) <= MOST_GROUPS


def fits(index_heads: int, index_dim: int) -> bool:
    """Whether qsa_scores.cu covers this indexer; another shape keeps the Triton ``_scores``."""

    return (index_heads, index_dim) == (HEADS, DIM)


def fast(prefill: bool, index_heads: int, index_dim: int) -> bool:
    """Whether a scratch scores on qsa_scores.cu and selects tiled from TILES_FROM: prompt buffers, for an indexer the
    kernel covers."""

    return prefill and fits(index_heads, index_dim)


def tiled(blocks: int, width: int, fast: bool, regs: int) -> bool:
    """``_select_tiles`` (rather than ``_select``) for rows of up to ``blocks`` blocks: when ``_select``'s ``width``
    (the next power of two from ``blocks``) passes its ``regs`` register width always, and from TILES_FROM blocks on a
    ``fast`` (prompt) scratch. Both list the same blocks."""

    return width > regs or (fast and blocks >= TILES_FROM)


@lru_cache(maxsize=1)
def _ext():
    from tensorfold.cuda.build import load

    here = Path(__file__).parent
    return load(name="tensorfold_qwen4_exp_qsa_v2", sources=[str(here / "qsa_scores.cpp"), str(here / "qsa_scores.cu")],
                extra_cuda_cflags=["-O3"], verbose=False)


def scores(iq: torch.Tensor, pooled: torch.Tensor, pos0: torch.Tensor, out: torch.Tensor, rows: int, blocks: int,
           ratio: int, top: int) -> None:
    """``attention._scores`` over ``blocks`` blocks for rows P0 .. P0 + rows - 1 into ``out`` [rows, NB]: the same
    words at the same positions, nothing else written."""

    _ext().scores(iq, pooled, pos0, out, int(rows), int(blocks), int(ratio), int(top))


def scores_groups(iq: torch.Tensor, pooled: torch.Tensor, pos0: torch.Tensor, out: torch.Tensor, groups: torch.Tensor,
                  rows: int, blocks: int, ratio: int, top: int) -> None:
    """``scores``, and each sparse row's largest ``_select`` key over every GROUP blocks into ``groups`` [rows, NG]
    int32 (a group's blocks past the row's complete ones count as key 0)."""

    _ext().scores_groups(iq, pooled, pos0, out, groups, int(rows), int(blocks), int(ratio), int(top))
