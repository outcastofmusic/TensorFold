"""DFlash2 block drafts for this family's targets (Qwen4-35B-A3B, Flash Next): GLM's drafter (``glm5_next/cuda/dflash2.py``) over this family's taps,
embedding and draft head. Drafts only propose and the target verifies them, so replies stay serial decoding's.

Taps: a checkpoint's ``target_layer_ids`` L name layer L's output, read one of two ways (TENSORFOLD_DFLASH2_TAPS).
"mix", the default, is the hyper-connection read-out that enters layer L + 1's attention (upstream TensorFold's
``dflash2_taps_test.zig``: "id L keeps layer L's output, the mix entering layer L + 1"). "mean" is the plain mean of
the four streams after layer L, which incoai's Flash Next drafter was trained on (its SGLang capture patch,
``patches/qwen38-dflash2-capture.patch``: "completed, zero-based layer outputs, averaged over the four
hyper-connection streams"). RadixArk's Qwen4 drafter reads ids 19, 23, 27, 31 and 35 of the 40 layers, incoai's
Flash Next drafter 5, 15, 25, 35 and 45 of 48; the checkpoint's config names the ids and widths. Its five layers attend a sliding window of 2,048 rows,
so only a reply's last 2,047 committed taps reach a draft whatever the context: the context sits in a ring of
``draft_ring_rows`` rows (2,112, 10.8 MB). The drafter counts positions from where its context starts. RoPE sees only
the distance between a block and its context, so a resumed or rebuilt context drafts as one carried from row 0.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from tensorfold.families.glm5_next.cuda import dflash2 as glm

DEPTH_ENV, CONFIDENCE_ENV = "TENSORFOLD_DFLASH2_DEPTH", "TENSORFOLD_DFLASH2_CONFIDENCE"
TAPS_ENV, TAP_MODES = "TENSORFOLD_DFLASH2_TAPS", ("mix", "mean")
CONFIDENCE = 0.3            # GLM's DFlash2 chain cut: stop before a draft once the chain's selector product is below


def check_config(cfg: dict, *, layers: int, hidden: int, vocab: int) -> tuple[int, ...]:
    """The layers whose attention read-out each tap copies (tap id + 1), or a ValueError naming what does not bind."""

    dc = cfg.get("dflash_config") or {}
    if "selector_top_k" not in dc or "target_layer_ids" not in dc:
        raise ValueError("--drafter: not a DFlash2 checkpoint (config.json has no dflash_config with a selector)")
    if int(cfg["hidden_size"]) != hidden:
        raise ValueError(f"--drafter: hidden size {cfg['hidden_size']} against the target's {hidden}")
    if int(cfg.get("vocab_size", vocab)) != vocab:
        raise ValueError(f"--drafter: vocabulary {cfg['vocab_size']} against the target's {vocab}")
    if not 0 <= int(dc["mask_token_id"]) < vocab:
        raise ValueError(f"--drafter: mask token {dc['mask_token_id']} lies outside the target's vocabulary")
    if int(dc.get("conv_kernel_size", 2)) != 2:
        raise ValueError("--drafter: only two-tap convolutions are ported")
    ids = tuple(int(i) for i in dc["target_layer_ids"])
    # the last layer's output is the mixer's read-out, which a prompt pass computes for its end rows only
    if not ids or any(not 0 <= i < layers - 1 for i in ids):
        raise ValueError(f"--drafter: taps {list(ids)} need layers 0 to {layers - 2} of the target's {layers}")
    return tuple(i + 1 for i in ids)


def settings() -> tuple[int, float]:
    """TENSORFOLD_DFLASH2_DEPTH (most drafts a round, default the block's 7) and TENSORFOLD_DFLASH2_CONFIDENCE."""

    depth = int(os.environ.get(DEPTH_ENV, "0").strip() or 0)
    confidence = float(os.environ.get(CONFIDENCE_ENV, str(CONFIDENCE)).strip() or CONFIDENCE)
    if depth < 0 or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"{DEPTH_ENV} is 0 (the block's) or more, {CONFIDENCE_ENV} a probability from 0 to 1")
    return depth, confidence


def tap_mode() -> str:
    """TENSORFOLD_DFLASH2_TAPS: "mix" (unset or empty) or "mean", the layer output a checkpoint was trained on (see
    the module's note). A wrong mode keeps replies exact and only lowers acceptance. Anything else stops the start."""

    value = os.environ.get(TAPS_ENV, "").strip() or TAP_MODES[0]
    if value not in TAP_MODES:
        raise ValueError(f"{TAPS_ENV}: {' or '.join(TAP_MODES)}, not {value!r}")
    return value


class Drafter(glm.Drafter):
    """GLM's drafter on one GPU, its block embedded by this family and scored by the target's draft head (the MTP
    head's vocabulary subset, 4-bit) or, without one, its full head."""

    def __init__(self, draft_dir: str | Path, w, *, capacity: int) -> None:
        cfg = json.loads((Path(draft_dir) / "config.json").read_text())
        if w.comm is not None:
            raise ValueError("--drafter: DFlash2 drafts on one GPU; drop --tp 2")
        self.tapped = check_config(cfg, layers=len(w.layers), hidden=w.cfg.hidden, vocab=w.cfg.vocab)
        base = SimpleNamespace(device=w.device, rank=0, world=1, comm=None, draft_head=None, head=None, embed=None,
                               vocab_offset=0)
        super().__init__(draft_dir, base, capacity=capacity, ring=True)
        self.target = w
        self.head = w.draft_head if w.draft_head is not None else w.head
        self.id_map = w.draft_ids if w.draft_head is not None else None
        self.logits = torch.empty((self.block - 1, getattr(self.head, "n", None) or w.cfg.vocab),
                                  dtype=torch.bfloat16, device=self.dev)
        depth, self.confidence = settings()
        self.depth = min(depth or self.block - 1, self.block - 1)
        self.mean_taps = tap_mode() == "mean"           # set_taps: the streams' mean in place of the read-out
        self.owner: tuple[int, int] | None = None      # (stream id, its taps in the context) under --parallel

    def _embed_block(self, x: torch.Tensor) -> None:
        from .forward import _embed

        _embed(self.target, self.ids, 1, x)

    def _top(self, h: torch.Tensor, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from .forward import _mm
        from .qmm import group_sums

        h = h.contiguous()
        _mm(h, self.head, group_sums(h), self.logits, SimpleNamespace(prefill=False, part=None))
        vals, local = torch.topk(self.logits.float(), self.top_k, dim=-1)
        return vals, (local if self.id_map is None else self.id_map[local]).to(torch.int32)

    def nbytes(self) -> int:
        return super().nbytes() + self.logits.numel() * 2

    @torch.no_grad()
    def warm(self, graphs: bool) -> None:
        """Capture the block pass and 1-``block``-row context updates (``graphs``), then compile the eager widths a
        prompt or a rebuild takes (64-row pieces and a remainder) on zero taps; the context ends empty."""

        if graphs:
            self.capture()
        self.rebuild(torch.zeros((self.window, self.tap_in.shape[1]), dtype=torch.bfloat16, device=self.dev))
        self.propose(0, self.depth, None, self.confidence)
        torch.cuda.synchronize()
        self.reset()
        self.owner = None

    @torch.no_grad()
    def rebuild(self, taps: torch.Tensor) -> None:
        """A fresh context from a stream's last committed taps (at most a window's: older rows reach no draft)."""

        self.reset()
        self.ahead = None
        if taps.shape[0]:
            self.add_taps(taps[-self.window:])

    def draft(self, pending: int, room: int, sampling, position: int) -> list[int]:
        """Up to ``room`` drafts after ``pending``, whose first lands at reply position ``position``."""

        return self.propose(pending, min(self.depth, room), sampling, self.confidence, first=position)


def set_taps(b, tapped: tuple[int, ...], hidden: int, *, mean: bool = False) -> None:
    """Give a buffer set its tap rows [rows, taps * hidden]; every forward through it then fills them, with the
    hyper-connection read-out or (``mean``) the mean of the streams (``forward._pre_moe``)."""

    b.taps = torch.empty((b.rows, len(tapped) * hidden), dtype=torch.bfloat16, device=b.ids.device)
    b.tap_at = {layer: k for k, layer in enumerate(tapped)}
    b.tap_width = hidden
    b.tap_mean = bool(mean)


class TapRing:
    """A stream's last ``rows`` committed tap rows on the device, in the order they were committed."""

    def __init__(self, rows: int, width: int, device) -> None:
        self.buf = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        self.rows, self.total = rows, 0

    def append(self, taps: torch.Tensor) -> None:
        n = taps.shape[0]
        if n > self.rows:
            taps, self.total, n = taps[-self.rows:], self.total + n - self.rows, self.rows
        idx = torch.arange(self.total, self.total + n, device=self.buf.device) % self.rows
        self.buf.index_copy_(0, idx, taps)
        self.total += n

    def last(self, n: int) -> torch.Tensor:
        n = min(n, self.total, self.rows)
        idx = torch.arange(self.total - n, self.total, device=self.buf.device) % self.rows
        return self.buf.index_select(0, idx)


def follow(drafter: Drafter, sid: int, ring: TapRing) -> None:
    """Bring the drafter's context to stream ``sid``'s committed taps: the rows since its last round when it drafted
    for the same stream and the ring still holds them, else a rebuild from the ring's last window."""

    owner = drafter.owner
    behind = ring.total - owner[1] if owner is not None and owner[0] == sid else -1
    if 0 <= behind <= ring.rows:
        if behind:
            drafter.add_taps(ring.last(behind))
    else:
        drafter.rebuild(ring.last(drafter.window))
    drafter.owner = (sid, ring.total)
