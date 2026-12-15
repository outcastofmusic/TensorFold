"""Flash Next's shared rounds on one GPU or two ranks, with exact prompt pieces and growing caches."""

from __future__ import annotations

import time

import numpy as np
import torch

from tensorfold.cuda.logprobs import capture

from tensorfold.cuda.capacity import LIMIT_ENV, available_bytes, cuda_limit_bytes
from tensorfold.cuda.memory_gate import MemoryGate, NoRoom, torch_live
from tensorfold.cuda.markers import MIN_GAP
from tensorfold.cuda.sampling import sample_streams
from tensorfold.cuda.streams import Stream, accept
from tensorfold.engine.exact_sampling import MARGIN, choose_rows
from tensorfold.engine.grammar import GrammarError

from .decode import (PREFILL_ROWS, WARM_TAIL, Engine, _gathered_fits, absorb, choose_gathered_streams,
                     entry_end, prefill_begin, tp_sample_rows)
from . import attn_multi, gdn_multi, image_rows, prefixes
from .forward import commit, compute, compute_mixed, converges, stage
from .mtp import mtp_compute, mtp_stage
from .state import Buffers, State
from .copy_drafts import CopyIndex
from .multi_solo import Alone, solo
from .multi_fill import FILL_GUARD, PASS_MIN, PromptPasses
from .prompt_plan import pieces_of, warm_widths
from .multi_tp import Link as Link
from .multi_tp import OutOfStep, TwoRanks
from ..cuda import CONFIDENCE, DEPTH, PRODUCT

FIRST, STEP = 256, 8192          # rows an idle slot keeps; rows a stream's caches grow by at a time
GIB = 1024**3
SHARE = 0.0                      # --decode-share: a round alone takes this share of its pass's time (0: whole passes)


def _slot(w, st: State, buf: Buffers, mbuf: Buffers, pbuf: Buffers, capacity: int, prefill_rows: int) -> Engine:
    """A one-sequence engine over a slot's state and the shared buffers (eager: no CUDA graphs)."""

    e = object.__new__(Engine)
    e.w, e.capacity, e.rows, e.prefill_rows = w, capacity, buf.rows, prefill_rows
    e.buf, e.mbuf, e.pbuf, e.st, e.graphs = buf, mbuf, pbuf, st, None
    e.stops = ()
    return e


class MultiDecoder(TwoRanks, Alone, PromptPasses):
    """Rounds over the live streams; ``slots`` streams at most, each with ``capacity`` tokens of context."""

    spec = None                  # staircut.py's Speculation, or None (the fixed confidence cut)
    count_drafters = False       # streams count drafts by drafter
    end_anchor = False           # a finished reply's end state is kept for a next turn that sends it back
    disk = None                  # TENSORFOLD_QWEN_STATES: kept states also on disk (disk_states.DiskStates), one GPU

    def __init__(self, w, *, slots: int, capacity: int, depth: int = DEPTH, confidence: float = CONFIDENCE,
                 stop_eos: bool = True, keep: int = 8, kv_dtype: str = "bf16", prefill_rows: int = PREFILL_ROWS,
                 share: float = SHARE, points=None, graphs: bool = True, vision=None, workspace_bytes: int = 0,
                 copy: bool = True, spec=None, count_drafters: bool = False, end_anchor: bool = False,
                 copy_rows: int | None = None, drafter=None, depths: tuple[tuple[int, int], ...] = (),
                 gap_s: float = 0.0) -> None:
        """``drafter`` (DFlash2, one GPU): a stream that drafts alone in its round drafts the block's chain in place of
        the MTP chain, from its own last committed taps (``dflash2.follow``); the MTP head still absorbs every row.
        ``depths`` (TENSORFOLD_DRAFT_DEPTHS, ``draft_depths``): an MTP chain's depth by the streams decoding, at most
        ``depth``. ``gap_s`` (TENSORFOLD_DECODE_GAP_MS): passes beside live streams sized to that gap between tokens."""
        self.link = self.follower = None
        # staircut.py's Speculation: each stream's chain depth and plain rounds (None: the fixed confidence cut)
        self.spec = spec if w.comm is None else None
        self.traces: dict[int, tuple] = {}      # stream id -> its next window's (probs, MTP steps, draft ms, alone)
        self.count_drafters = bool(count_drafters)    # streams count drafts by drafter (Stream.drafters)
        self.end_anchor = bool(end_anchor) and w.comm is None and depth > 0 and w.mtp is not None
        self.copy = bool(copy)                       # copy drafts (copy_drafts.py) for streams that draft
        # the widest window a copy verifies (TENSORFOLD_COPY_ROWS); every buffer and slot holds it
        self.copy_rows = max(depth + 1, copy_rows or 0) if self.copy else depth + 1
        self.planning, self.pass_plan, self.mixed_plan = False, None, None
        self.pass_index, self.pass_width = 0, prefill_rows
        self.w, self.depth, self.confidence, self.capacity = w, depth, confidence, capacity
        self.points = points                         # a prompt's message starts to keep states at, or None
        self.vision = vision
        self.eos = tuple(w.cfg.eos) if stop_eos else ()
        rows = slots * self.copy_rows
        # a round's window and a prompt pass share each layer's expert launch: the pass's buffers hold both
        self.converged, self.prefill_rows = converges(w), prefill_rows
        # rounds beside a filling prompt size its pass so decoding keeps ``share`` of the pass's time (0: whole passes)
        self.share, self.round_s, self.row_s = share, None, None
        self.gap_s = float(gap_s)
        self.depths = tuple((n, min(d, depth)) for n, d in depths)
        self.buf = Buffers(w, rows, capacity, moe_prefill=True)
        self.mbuf = Buffers(w, rows, capacity) if w.mtp is not None else None
        self.pbuf = Buffers(w, prefill_rows + (rows if self.converged else 0), capacity, prefill=True)
        self.gdn = gdn_multi.Scratch(w, rows)            # every stream's DeltaNet rows, one launch a step
        self.held: dict[int, list[int]] = {}             # stream id -> last round's kept rows, folded in next round
        # slots start small and grow with their stream's context, up to the window, while the gate has room
        self.free = [State(w, min(capacity, FIRST), self.copy_rows, kv_dtype, limit=capacity) for _ in range(slots)]
        self.slots = list(self.free)
        self.solo = (solo(w, self.free[0], capacity, depth, self.pbuf, self.copy_rows)
                     if graphs and depth > 0 and self.mbuf is not None else None)
        self.solo_on = self.solo is not None
        self.drafter = drafter if w.comm is None and depth > 0 and self.mbuf is not None else None
        self.rings: dict = {}                            # stream id -> its last committed DFlash2 taps (TapRing)
        self.ring_pool: list = []
        if self.drafter is not None:                     # before the gate measures what is free
            from .dflash2 import TapRing, set_taps

            for b in (self.buf, self.pbuf) + ((self.solo.buf,) if self.solo is not None else ()):
                set_taps(b, self.drafter.tapped, w.cfg.hidden, mean=self.drafter.mean_taps)
            self.ring_pool = [TapRing(self.drafter.window, self.buf.taps.shape[1], w.device) for _ in range(slots)]
        # a gate's cut inside a live stream (_spliced): its fix rides as drafts, which one GPU's MTP rounds carry
        self.splices = w.comm is None and depth > 0 and self.mbuf is not None
        self.slot_bytes = sum(t.numel() * t.element_size() for t in _tensors(self.free[0]))
        self.window_bytes = self.free[0].cache_bytes(capacity)          # one stream's caches at the full window
        free = torch_live(torch, available_bytes) if torch.cuda.is_available() else None
        # the mapped n-gram tables are not held back (they barely fit on a Spark); lookups page from disk instead
        live = free
        self.memory_gate = MemoryGate(
            live() if live is not None else 1 << 62, reserve=max(2 * GIB, workspace_bytes), live=live)
        self.streams: dict[int, Stream] = {}
        self.filling: list[Stream] = []                  # admitted, prompts still prefilling (oldest first)
        self.fills: dict[int, list] = {}                 # stream id -> [its engine, drafts?, next row, kept states]
        self.passed = {}
        self.arrived = lambda: False
        self.fill_yield = False
        self.next_id = 0
        self.draft_host = w.draft_ids.cpu().numpy() if w.draft_ids is not None else None
        self.kept: list[tuple[list[int], State, dict, torch.Tensor | None]] = []   # (ids, slot, snapshot, tail)
        self.keep = keep

    def _depth_now(self) -> int:
        """An MTP chain's most drafts this round: ``depths``'s for the streams decoding, else ``depth``."""

        if not getattr(self, "depths", ()):
            return self.depth
        from .draft_depths import depth_for

        return depth_for(self.depths, sum(1 for s in self.streams.values() if not s.done))

    def _busy(self) -> set[int]:
        return {id(s.st) for s in [*self.streams.values(), *self.filling]}

    def _drop_kept(self, st: State) -> None:
        self.kept = [k for k in self.kept if k[1] is not st]

    def _give_back(self, st: State) -> None:
        """A failed admission's slot: no kept state points at it any more, and it is free again."""

        self._drop_kept(st)
        self.free.append(st)

    def _grow(self, st: State, rows: int, *, alone: bool = False, protect: State | None = None) -> bool:
        """Grow caches while the gate has room; one stream may use its startup allowance within an explicit cap."""

        if rows <= st.capacity or st.capacity >= st.limit:       # admission's count keeps a stream within its window
            return True
        size = min(st.limit, -(-rows // STEP) * STEP)
        if self._is_solo(st):                    # each resize recaptures its graphs: double, so they rarely do
            size = min(st.limit, max(size, 1 << (st.capacity - 1).bit_length() + 1))
        before = st.cache_bytes()
        grow = st.cache_bytes(size) - before
        while not self.memory_gate.fits(grow + st.layer_bytes(size)):     # a layer's old buffers stay until its copy
            if not self._evict_kept(st, protect=protect):
                if alone:
                    limit = cuda_limit_bytes() if torch.cuda.is_available() else None
                    if limit is not None:
                        # A lone stream may use its startup reserve without exceeding the copy peak cap.
                        peak = int(torch.cuda.memory_allocated()) + grow + st.layer_bytes(st.capacity)
                        if peak > limit:
                            if self.filling:
                                return False             # a filling request can finish and release its slot
                            raise NoRoom(
                                f"Growing this request's attention caches to {size} tokens would exceed "
                                f"{LIMIT_ENV}={limit / GIB:g}: the estimated copy peak is {peak / GIB:.2f} GiB. "
                                "Shorten the prompt or max_tokens, reduce --context or --parallel, or raise "
                                f"{LIMIT_ENV} if more GPU memory is available.")
                    break
                return False
        self._state_changed(st)
        try:
            added = st.resize(size)
        except Exception:
            self.memory_gate.take(st.cache_bytes() - before)
            raise
        self.memory_gate.take(added)
        if self.planning and alone:
            self.actions[-1].append("alone")
        if not self.planning and torch.cuda.is_available():
            torch.cuda.empty_cache()             # the old buffers back to the system: MemAvailable stays true
        return True

    def _is_solo(self, st: State) -> bool:
        if self.solo is None:
            return False
        solo = self.solo.st                      # while planning both are Shadows of the real slots: compare those
        return getattr(st, "source", st) is getattr(solo, "source", solo)

    def _shrink(self, st: State, *, release: bool = False, force: bool = False) -> None:
        """Return idle caches to the gate, retaining the graph slot unless memory or cleanup requires its release."""

        st.reset(self.w)
        if force or st.capacity > FIRST and (release or not self._is_solo(st)):
            self._state_changed(st)
            self.memory_gate.give(-st.resize(min(FIRST, st.limit)))

    def _evict_kept(self, keep: State, *, protect: State | None = None) -> bool:
        """Free the oldest idle kept prompt end (never ``keep``); False when none is left."""

        busy = self._busy()
        for ids, st, _, _ in self.kept:
            if st is not keep and st is not protect and id(st) not in busy:
                self._drop_kept(st)
                self._shrink(st, release=True)
                if all(f is not st for f in self.free):
                    self.free.append(st)
                return True
        solo = None if self.solo is None else self.solo.st
        if (solo is not None and solo is not keep and solo is not protect
                and id(solo) not in busy and solo.capacity > FIRST):
            self._shrink(solo, release=True)
            return True
        return False

    def _make_room(self) -> list[Stream]:
        """Before a round: grow each live window oldest-first; a stream that can't grow makes the newest end."""

        live = sorted((s for s in self.streams.values() if not s.done), key=lambda s: s.sid)
        blocked, ended = False, []
        for s in live:
            rows = max(s.st.pos, s.st.mtp_len) + len(s.drafts) + self.depth + 2
            try:
                s.waiting = rows > s.st.capacity if blocked else not self._grow(s.st, rows, alone=len(live) == 1)
            except NoRoom as exc:
                s.error, s.done, s.waiting = exc, True, False
                self.held.pop(s.sid, None)
                self._drop_kept(s.st)
                self.memory_gate.ends += 1
                ended.append(s)                          # finish() releases only this request's slot
                continue
            blocked = blocked or s.waiting
        if live and live[0].waiting and len(live) > 1:        # even the oldest can't grow: the newest ends
            newest = live[-1]
            newest.error = RuntimeError(
                f"This server ran out of memory with {len(live)} streams decoding, so the newest (this request, after "
                f"{len(newest.out)} tokens) was stopped for the older ones to finish. Retry it, shorten the prompt or "
                "max_tokens, or start the server with a smaller --parallel.")
            newest.done, newest.waiting = True, False
            self.memory_gate.ends += 1
            self.streams.pop(newest.sid, None)
            self.held.pop(newest.sid, None)
            if getattr(self, "rings", None):
                self._release_ring(newest.sid)
            self._drop_kept(newest.st)
            self._shrink(newest.st, release=True)
            self.free.append(newest.st)
            return [*ended, newest, *self._make_room()]
        for s in live:
            if s.waiting:
                self._flush(s)                 # shared scratch will be reused while this stream waits
        self.memory_gate.waits += any(s.waiting for s in live)
        return ended

    def _slot_for(self, prompt: list[int], reuse: bool, salt: str | None = None):
        """Reuse kept prefixes with ``salt``, preferring the graph slot among otherwise free destinations."""

        if self.solo is not None and any(st is self.solo.st for st in self.free):
            self.free = [st for st in self.free if st is not self.solo.st] + [self.solo.st]
        return prefixes.slot_for(self, prompt, reuse, salt)

    def _remember(self, ids: list[int], st: State, snap: dict, tail, salt: str | None = None) -> None:
        prefixes.remember(self, ids, st, snap, tail, salt)

    def _on_disk(self, s: Stream):
        """The disk state ``s`` resumes from when it is a longer prefix of the prompt than any kept in memory. A salted
        request reads none: the disk store holds unsalted states only."""

        if self.disk is None or not s.draft or s.vision is not None or s.transient or s.cache_salt is not None:
            return None
        best = prefixes.longest(self.kept, list(s.prompt))
        return self.disk.find(s.prompt, len(best[0]) if best is not None else 0, lambda e: True)

    def _load_disk(self, entry, st: State) -> dict | None:
        """Read a disk state into ``st`` (a slot no kept state holds) and keep it; None when it did not read."""

        from .disk import load

        resume = load(self.disk, entry, st)
        if resume is not None:
            self._remember(list(entry.ids), st, resume["state"], resume["tail"])
        return resume

    def persist(self, stop) -> int:
        """Write the kept states not on disk yet, newest first; the scheduler's worker calls it with no stream live, so
        every kept state's rows are still in its slot. ``stop()`` between blocks leaves the rest for the next try."""

        if self.disk is None or self.live():
            return 0
        from .disk import persist

        return persist(self.disk, prefixes.unsalted(self.kept), stop)

    def live(self) -> int:
        return len(self.streams) + len(self.filling)

    @torch.no_grad()
    def warm(self) -> None:
        """Warm a full prompt chunk, a cut partial chunk, drafts and a shared round, then discard their state."""

        self.solo_on = False
        try:
            for width in warm_widths(self.prefill_rows):     # each width TENSORFOLD_LONG_PIECE_TOKENS switches to
                with pieces_of(width, self.prefill_rows):
                    s = Stream([0] * min(width + WARM_TAIL + 1, self.capacity - self.depth - 2), 2)
                    self.admit(s)
                    if not s.done:
                        self.round()                         # the whole prompt (nothing else decodes), then a round
                    self.streams.pop(s.sid, None)
                    self._release_ring(s.sid)
                    self._drop_kept(s.st)
                    self._shrink(s.st)
                    if all(f is not s.st for f in self.free):
                        self.free.append(s.st)
        finally:
            self.solo_on = self.solo is not None
        if self.solo is not None:                    # last: the graph slot's rows are the ones requests will find
            drafts = min(self.drafter.depth, self.copy_rows - 1) if self.drafter is not None else 0
            self.solo.graphs.warm(max(self.depth, drafts) + 1)
            self.solo.st.reset(self.w)               # the captures wrote its state
        if self.spec is not None:
            self._price_windows()

    @torch.no_grad()
    def _price_windows(self) -> None:
        """``spec``'s prior: a shared round's verify of 1 to depth + 1 rows for one stream, timed on a scratch slot."""

        from .decode import time_windows

        if not self.free:
            return
        st = self.free[-1]
        st.reset(self.w)

        def run(rows: int) -> None:
            segs = stage(self.w, self.buf, [(st, [0] * rows)])
            self.buf.gdn_tables = gdn_multi.Tables(self.w, self.gdn, segs, [[]])
            self.buf.attn_step = attn_multi.Step(self.w, segs, mtp=False)
            try:
                compute(self.w, segs, self.buf)
            finally:
                self.buf.gdn_tables = self.buf.attn_step = None

        try:
            self.spec.prices.prior = {0: time_windows(run, range(1, self.depth + 2))}
        finally:
            st.reset(self.w)

    @torch.no_grad()
    def admit(self, s: Stream, told=None) -> None:
        """Queue a request in a free slot (a kept prompt end it extends, if any); rounds prefill its prompt."""

        room = self.capacity - len(s.prompt) - self.depth - 1
        if room < 1:
            raise ValueError(f"a prompt of {len(s.prompt)} tokens leaves no room in the {self.capacity}-token context")
        s.count = max(1, min(s.count, room))
        if s.splice is not None and not (self.splices and s.draft and s.constraint is None and s.probabilities is None):
            raise ValueError("a gate cuts inside a stream only for drafted text without a grammar or logprobs")
        if any(x.waiting for x in self.streams.values()):
            raise NoRoom("streams already wait for memory; a new request waits until one finishes")
        if self.w.comm is not None and any(x is not None for x in (s.constraint, s.probabilities)):
            raise ValueError("concurrent Flash Next on two ranks serves text without grammars or logprobs")
        t0 = time.perf_counter()
        if self.w.comm is not None:
            s.transient = False                  # rank 1 keeps every state rank 0 keeps: the ranks' slots must agree
            if s.vision is not None and self.link is not None and not hasattr(s.vision, "features"):
                # rank 0 encodes first, so a refused image fails here alone; a readmitted request keeps its features
                if self.vision is None:
                    raise ValueError("image inputs require starting this server with --vision")
                s.vision = self.vision.encode(s.vision, s.prompt)
            st, resume, s.cached = self._prepare_admission(s, told)
        else:
            entry = self._on_disk(s)             # a longer prefix on disk than any kept here: a slot of its own
            st, resume, s.cached = self._slot_for(list(s.prompt), s.draft and s.vision is None and entry is None,
                                                  s.cache_salt)
        if self.w.comm is None:
            try:
                if not self._grow(st, len(s.prompt) + self.depth + 2,
                                  alone=not self.streams and not self.filling):
                    raise NoRoom(f"a {len(s.prompt)}-token prompt waits for memory until a live stream finishes")
            except NoRoom:
                if resume is None:
                    self.free.append(st)
                else:
                    self._remember(list(s.prompt[:s.cached]), st, resume["state"], resume["tail"], s.cache_salt)
                raise
            except Exception:                    # the request fails; its slot goes back, as below
                self._give_back(st)
                raise
            if entry is not None:
                read = time.perf_counter()
                try:
                    resume = self._load_disk(entry, st)
                except Exception:
                    self._give_back(st)
                    raise
                s.cached, s.disk_tokens = (len(entry.ids),) * 2 if resume is not None else (0, 0)
                s.disk_s = time.perf_counter() - read
        e = _slot(self.w, st, self.buf, self.mbuf, self.pbuf, self.capacity, self.prefill_rows)
        mtp = s.draft and self.depth > 0 and self.mbuf is not None
        try:
            begin = prefill_begin(e, s.prompt, mtp=mtp, resume=resume)
            image_rows.begin(e, s, self.vision)
        except Exception:
            self._give_back(st)
            raise
        if self.w.comm is not None:
            e.stops = list(s.stops)
        else:
            e.stops = sorted({p for p in self.points(s.prompt) if begin + MIN_GAP <= p < entry_end(s.prompt)}) \
                if s.draft and not s.transient and st.image_positions is None and self.points is not None else []
        s.sid, s.st = self.next_id, st
        self.next_id += 1
        if getattr(self, "drafter", None) is not None:
            ring = self.ring_pool.pop() if self.ring_pool else None
            if ring is None:
                from .dflash2 import TapRing

                ring = TapRing(self.drafter.window, self.buf.taps.shape[1], self.w.device)
            ring.total = 0
            self.rings[s.sid] = ring
        s.prefill_s = time.perf_counter() - t0
        self.fills[s.sid] = [e, mtp, begin, None]
        self.filling.append(s)

    def _ends(self, s: Stream) -> tuple[int, ...]:
        """The end tokens that end this stream: none when its request ignores them (``ignore_eos``)."""

        return self.eos if s.stop_eos else ()

    @torch.no_grad()
    def round(self, told=None) -> list[Stream]:
        """One round over the live streams, with the next prompt pass in the same forward while prompts fill."""

        if self.w.comm is not None:
            ended, solo_sid = self._prepare_round(told)
        else:
            ended, solo_sid = self._make_room(), None
            self.pass_plan = self.mixed_plan = None
        live = [s for s in self.streams.values() if not s.done and not s.waiting]
        if self.filling and (not live or not self.converged):
            ended += self._fill()                      # passes alone; a prompt that ends here joins this round
            live = [s for s in self.streams.values() if not s.done and not s.waiting]
        if not live:
            return ended
        grammars, failed = {}, []
        for s in live:                                   # a grammar cuts the drafts no accepted path can hold
            if s.constraint is not None:
                tokens = [s.out[-1]] + list(s.drafts)
                try:
                    grammars[s.sid] = s.constraint.window(tokens, list(range(-1, len(tokens) - 1)))
                except GrammarError as exc:              # this request ends with its error, the others go on
                    s.error, s.done = exc, True
                    self.held.pop(s.sid, None)
                    failed.append(s)
                    continue
                s.drafts = grammars[s.sid].tokens[1:]
        live = [s for s in live if not s.done]
        if not live:
            return failed + ended
        use_solo = solo_sid is not None if self.w.comm is not None else (
            self.solo_on and not ended and not self.filling and len(self.streams) == 1
            and len(live) == 1 and live[0].draft and live[0].constraint is None and live[0].splice is None
            and live[0].st.image_positions is None and self._solo_ready(live[0]))
        if use_solo:
            s = live[0]
            if self.w.comm is None:
                self._move_to_solo(s) if s.st is not self.solo.st else self._flush(s)
            return failed + ended + self._solo_round(s)
        t0 = time.perf_counter()
        windows = [(s.st, [s.out[-1]] + list(s.drafts)) for s in live]
        segs = stage(self.w, self.buf, windows)
        # a pass shares the round's forward only where their experts share a launch; else _fill ran it between rounds
        width = self.pass_width if self.w.comm is not None else self._pass_rows()
        pieces, psegs = (self._pieces(width) if self.filling and self.converged else []), None
        if pieces and self.mixed_plan is not None:
            if [[s.sid, a, n] for s, a, n in pieces] != self.mixed_plan[self.pass_index]:
                raise OutOfStep("mixed prompt pieces differ from the agreed round")
        cuts = []
        if pieces:
            self._note_passed(pieces)
            try:
                psegs = stage(self.w, self.pbuf, [(s.st, s.prompt[a:a + n]) for s, a, n in pieces])
                cuts = self._cuts(pieces, psegs)
            except Exception as exc:                     # noqa: BLE001  (the pass's requests fail, the round goes on)
                ended += self._failed(pieces, exc)
                pieces = []
        held = [self.held.pop(s.sid, []) for s in live]
        tables = self.buf.gdn_tables = gdn_multi.Tables(self.w, self.gdn, segs, held)
        self.buf.attn_step = attn_multi.Step(self.w, segs, mtp=False)
        try:
            if pieces:                                 # the window and the pass: each layer's experts once for both
                pends = self._end_rows(pieces, psegs)
                logits, heads = compute_mixed(self.w, segs, self.buf, psegs, self.pbuf, ends=pends, cuts=cuts,
                                              score=self._scored(pieces, psegs))
                heads = heads[:len(pends)].clone() if pends else None
                candidates = self._prompt_candidates(len(pends))
            else:
                logits = compute(self.w, segs, self.buf)
        finally:
            self.buf.gdn_tables = self.buf.attn_step = None
        lasts = self._absorb(pieces, psegs, cuts) if pieces else None
        starts = [a0 for _, a0, _ in segs] + [segs[-1][2]]
        for s, (_, a0, a1) in zip(live, segs):
            if s.sid in grammars:
                s.constraint.mask(logits[a0:a1], grammars[s.sid])
        positions = [[st.pos + 1 + r for r in range(a1 - a0)] for st, a0, a1 in segs]
        samplings = [s.sampling for s in live]
        if self.w.comm is None:
            sampled = sample_streams(logits, starts, positions, samplings)
        elif all(_gathered_fits(smp) for smp in samplings):
            sampled = choose_gathered_streams(self.w, self.buf.cand_all, starts[-1], starts, positions, samplings)
        else:
            sampled = [tp_sample_rows(self.w, logits[a0:a1], pos, smp, offset=int(self.w.meta["vocab_offset"]))
                       for (_, a0, a1), pos, smp in zip(segs, positions, samplings)]
        paths = [accept(tokens, list(range(-1, len(tokens) - 1)), rows, s.count - len(s.out), self._ends(s))
                 for s, (_, tokens), rows in zip(live, windows, sampled)]
        paths = [self._spliced(s, tokens, rows, path, end)
                 for s, (_, tokens), rows, (path, end) in zip(live, windows, sampled, paths)]
        for s, (_, tokens), (_, a0, _), (path, end), pos in zip(live, windows, segs, paths, positions):
            if s.probabilities is not None:
                capture(logits, [tokens[r] for r in path[1:]] + [end], [pos[r] for r in path],
                        s.probabilities, rows=[a0 + r for r in path])
        for s, rows in zip(live, gdn_multi.keep(tables, [len(path) for path, _ in paths])):
            self.held[s.sid] = rows                      # the next round's trees fold these rows in first
        kept = []
        positions0 = [s.st.pos for s in live]
        for s, (_, tokens), (st, a0, a1), rows, (path, end) in zip(live, windows, segs, sampled, paths):
            commit(self.w, st, self.buf, a1 - a0, len(path), at=a0, states=False)
            if s.sid in getattr(self, "rings", {}):
                self.rings[s.sid].append(self.buf.taps[a0:a0 + len(path)])
            s.committed.extend(tokens[:len(path)])
            s.counted(len(tokens))
            if s.drafters is not None and len(tokens) > 1:
                s.by_drafter(s.drafter, len(tokens) - 1, len(path) - 1)
            if s.drafter == "copy" and len(tokens) > 1:
                s.copies.verified(len(tokens) - 1, len(path) - 1)
            new = [tokens[r] for r in path[1:]] + [end]
            if s.constraint is not None:
                try:
                    s.constraint.advance(new)
                except GrammarError as exc:
                    s.error = exc
            last = s.error is not None or len(s.out) + len(new) >= s.count or end in self._ends(s)
            # a spliced stream's rows are followed by the tokens it wrote: a fix's, whatever the rows sampled
            kept.append((s, a0, rows[:len(path)] if s.splice is None else new, new, last))
            if s.copies is not None:                     # the copy index sees the round's tokens before the next draft
                s.copies.extend(new)
        if self.end_anchor:
            for s, a0, keep, new, last in kept:
                if last:
                    self._keep_end(s, a0, keep, len(new))
        drafting = [(s, a0, keep) for s, a0, keep, _, last in kept if s.draft and not last]
        if self.spec is None:
            self._draft_all(drafting)
        else:
            self._learn(live, windows, paths, positions0, (time.perf_counter() - t0) * 1e3, alone=not pieces)
            self._draft_cut_all(drafting)
        for s, _, _, new, _ in kept:
            if s.error is not None:
                s.done = True
                continue
            s.take(new, self._ends(s))
        spent = time.perf_counter() - t0
        self._timed(spent, sum(n for _, _, n in pieces))
        if pieces:                                     # prompts that ended in this round's pass join the next
            ended += self._joined(pieces, heads, lasts, spent / len(pieces), candidates)
        done = [s for s in live if s.done]
        for s in done:                                   # a finished stream's state is never read again
            self.held.pop(s.sid, None)
            if getattr(self, "spec", None) is not None:      # (host tests run this method on a bare instance)
                self.traces.pop(s.sid, None)
        return failed + done + ended

    @staticmethod
    def _force(s: Stream, room: int) -> list[int]:
        """The next window's drafts from a fix's waiting tokens."""

        drafts, s.forced = s.forced[:room], s.forced[room:]
        s.forcing = len(drafts)
        return drafts

    @staticmethod
    def _spliced(s: Stream, tokens: list[int], rows: list[int], path: list[int], end: int) -> tuple[list[int], int]:
        """(path, end) after the stream's gates: a fix's drafts are kept unverified, and a cut ends the path there.

        The cut's token and every later one stay uncommitted, so the fix is written into the live stream and the reply
        goes on from it; the gates run here, on the worker, before the round commits."""

        if s.splice is None:
            return path, end
        n, s.forcing = s.forcing, 0
        if n:
            kept = min(n, max(s.count - len(s.out), 1) - 1)
            path = list(range(kept + 1))
            if kept < n:                                 # the reply's count ends inside the fix
                return path, tokens[kept + 1]
            if s.forced:                                 # the fix goes on in the next window
                return path, s.forced.pop(0)
            end = rows[n]
        try:
            hit = s.splice([tokens[r] for r in path[n + 1:]] + [end])
        except Exception as exc:                         # noqa: BLE001  (this request ends with its gate's error)
            s.error = exc
            return path, end
        if hit is None or not hit[1]:
            return path, end
        at, fix = hit
        s.forced = [int(t) for t in fix[1:]]
        return path[:n + at + 1], int(fix[0])

    def _keep_end(self, s: Stream, a0: int, keep: list[int], kept_rows: int) -> None:
        """A finished reply's state where its committed tokens end, kept like a prompt state (the MTP head one row
        behind, the last row's stream as the tail), so a next turn that sends the reply back resumes after it.

        Its bits are the decode's, which a prefill of the same tokens does not reproduce: a resumed next turn is the
        model's continuation of the same text, but not bit for bit a cold run's."""

        st = s.st
        if (s.error is not None or not s.draft or s.transient or s.splice is not None or st.image_positions is not None
                or len(keep) != kept_rows):
            return
        self._flush(s)                                   # the round's recurrent rows, held for the next round
        if st.mtp_drafted:
            st.set_mtp_len(st.mtp_len - st.mtp_drafted)
            st.mtp_drafted = 0
        if kept_rows > 1:
            e = _slot(self.w, st, self.buf, self.mbuf, self.pbuf, self.capacity, self.prefill_rows)
            absorb(e, self.buf.streams[a0:a0 + kept_rows - 1], keep[:kept_rows - 1])
        if st.mtp_len != st.pos - 1:                     # a head that lost rows earlier: no state to resume
            return
        tail = self.buf.streams[a0 + kept_rows - 1:a0 + kept_rows].clone()
        self._remember(list(s.prompt) + list(s.committed), st, st.snapshot(), tail, s.cache_salt)

    def _learn(self, live: list, windows: list, paths: list, positions: list[int], ms: float, alone: bool) -> None:
        """Each stream's verified window teaches ``spec`` its calibration; a round run by one stream alone, its prices
        too."""

        timed = alone and len(live) == 1
        for s, (_, tokens), (path, _), context in zip(live, windows, paths, positions):
            trace = self.traces.pop(s.sid, None)
            if trace is None:
                continue
            probs, steps, draft_ms, drafted_alone = trace
            if len(tokens) == 1:
                self.spec.plain_round(context, ms + draft_ms, timed=timed and drafted_alone)
            else:
                self.spec.verified(context, probs, len(tokens), len(path) - 1, timed=timed and drafted_alone,
                                   verify_ms=ms, draft_ms=draft_ms, steps=steps)

    def _draft_cut_all(self, streams: list) -> None:
        """``_draft_all`` under ``spec``: each MTP chain's depth by ``spec``, cut to ``spec.keep``; its trace kept."""

        t = time.perf_counter()
        probs: dict[int, list[float]] = {}
        steps = self._draft_all(streams, probs) or {}
        ms = (time.perf_counter() - t) * 1e3
        for s, _, _ in streams:
            got = probs.get(s.sid, [])
            if got:
                n = self.spec.keep(s.st.pos, got)
                s.drafts, got = s.drafts[:n], got[:n]
            self.traces[s.sid] = (got, steps.get(s.sid, 1), ms, len(streams) == 1)

    def _draft_all(self, streams: list, probs: dict | None = None):
        """Streams absorb kept rows and chain drafts one step a depth; a copying stream still absorbs, then sits out.

        ``probs`` (under ``spec``): filled with each MTP chain's draft probabilities; a stream ``spec`` sends to a
        plain round sits out as a copying one does, and the MTP steps each stream ran are returned."""

        for s, _, _ in streams:
            s.drafts, s.drafter = [], "mtp"
        left = {s.sid: s.count - len(s.out) - len(keep) for s, _, keep in streams}
        most = self._depth_now()
        room = {sid: min(most, n) for sid, n in left.items()}
        todo = [(s, a0, keep) for s, a0, keep in streams if room[s.sid] > 0 and self.mbuf is not None]
        if not todo:
            return
        copying: set[int] = set()
        for s, _, _ in todo:
            if s.forced:                                 # a fix's tokens: drafts the next round keeps (_spliced)
                s.drafts, s.drafter = self._force(s, room[s.sid]), "fix"
                copying.add(s.sid)
            elif s.copies is not None:
                copied = s.copies.chain(left[s.sid])
                if copied:
                    s.drafts, s.drafter = copied, "copy"
                    copying.add(s.sid)
        if probs is not None:
            for s, _, _ in todo:
                if s.sid not in copying and self.spec.plain(s.st.pos, measure=len(streams) == 1):
                    copying.add(s.sid)                   # a plain round: the head absorbs, nothing is drafted
            steps = {s.sid: 1 for s, _, _ in todo}
        for s, _, _ in todo:
            st = s.st
            if st.mtp_drafted:
                st.set_mtp_len(st.mtp_len - st.mtp_drafted)
                st.mtp_drafted = 0
        windows = [(s.st, keep, self.buf.streams[a0:a0 + len(keep)]) for s, a0, keep in todo]
        segs = mtp_stage(self.w, self.mbuf, windows)
        logits = self._mtp(segs)
        for (s, _, keep), (st, a0, a1) in zip(todo, segs):
            st.set_mtp_len(st.mtp_len + len(keep))
        active = [(s, a1 - 1) for s, (_, _, a1) in zip([t[0] for t in todo], segs)]
        if len(copying) == len(active):
            return steps if probs is not None else None
        if getattr(self, "drafter", None) is not None and probs is None and len(todo) == 1:
            s, _, keep = todo[0]                         # drafting alone: the block's chain (upstream's lone rounds)
            self._dflash(s, keep[-1], left[s.sid])
            return None
        chance: dict[int, float] = {}            # stream id -> the product of its drafts' probabilities (PRODUCT)
        for j in range(self.depth):
            # level one picks for every absorbed stream (the two-rank gather reads them in order); copiers drop out
            picks = self._picks(logits, [s.st.pos + 1 + j for s, _ in active], [s.sampling for s, _ in active])
            nxt = []
            for (s, row), (d, p) in zip(active, picks):
                if s.sid in copying:
                    continue
                if probs is not None:                    # spec decides how deep each chain runs
                    got = probs.setdefault(s.sid, [])
                    s.drafts.append(d)
                    got.append(p)
                    if j + 1 < room[s.sid] and self.spec.more(s.st.pos, got):
                        nxt.append((s, row, d))
                        steps[s.sid] += 1
                    continue
                chance[s.sid] = chance.get(s.sid, 1.0) * p
                low = self.confidence > 0 and (p < self.confidence or chance[s.sid] < PRODUCT)
                if low and j > 0:
                    continue
                s.drafts.append(d)
                if not low and j + 1 < room[s.sid]:
                    nxt.append((s, row, d))
            if not nxt:
                return steps if probs is not None else None
            windows = [(s.st, [d], self.mbuf.streams[row:row + 1]) for s, row, d in nxt]
            segs = mtp_stage(self.w, self.mbuf, windows)
            logits = self._mtp(segs)
            for s, _, _ in nxt:
                s.st.set_mtp_len(s.st.mtp_len + 1)
                s.st.mtp_drafted += 1
            active = [(s, a0) for (s, _, _), (_, a0, _) in zip(nxt, segs)]
        return steps if probs is not None else None

    def _dflash(self, s: Stream, pending: int, left: int) -> None:
        """``s``'s next drafts from the DFlash2 block after ``pending`` (its committed rows' taps in its ring)."""

        from .dflash2 import follow

        follow(self.drafter, s.sid, self.rings[s.sid])
        room = min(left, self.copy_rows - 1)            # a slot's window holds the pending row and the drafts
        s.drafts, s.drafter = self.drafter.draft(pending, room, s.sampling, s.st.pos + 1), "dflash2"

    def _release_ring(self, sid: int) -> None:
        ring = self.rings.pop(sid, None)
        if ring is not None:
            self.ring_pool.append(ring)

    def _mtp(self, segs: list) -> torch.Tensor:
        """An MTP step over every drafting stream, its attention one launch a kernel for all of them."""

        self.mbuf.attn_step = attn_multi.Step(self.w, segs, mtp=True)
        try:
            return mtp_compute(self.w, segs, self.mbuf)
        finally:
            self.mbuf.attn_step = None

    def _picks(self, logits: torch.Tensor, positions: list[int], samplings: list) -> list[tuple[int, float]]:
        """Each row's keyed draft and its probability at temperature 1, one read-back (drafts change speed only)."""

        if self.w.comm is not None:
            return self._picks_tp(logits, positions, samplings)
        row = logits.float()
        k = max([int(s.top_k) + MARGIN for s in samplings if s is not None and s.temperature > 0 and s.top_k] or [1])
        k = min(k, row.shape[1])
        vals, idx = torch.topk(row, k, dim=-1, sorted=False)
        top, col = row.max(dim=-1, keepdim=True)
        lse = torch.logsumexp(row, dim=-1, keepdim=True)
        got = torch.cat([vals, idx.float(), top, col.float(), lse], dim=1).cpu().numpy()
        out = []
        for i, (pos, smp) in enumerate(zip(positions, samplings)):
            g = got[i]
            lse_i = float(g[2 * k + 2])
            if smp is None or smp.temperature <= 0:
                c = int(g[2 * k + 1])
                out.append((int(self.draft_host[c]) if self.draft_host is not None else c,
                            float(np.exp(float(g[2 * k]) - lse_i))))
                continue
            cols = g[k:2 * k].astype(np.int64)
            ids = self.draft_host[cols] if self.draft_host is not None else cols
            tok = choose_rows(g[None, :k].astype(np.float32), ids[None, :], [pos], smp)[0]
            hit = np.nonzero(ids == tok)[0]
            out.append((int(tok), float(np.exp(float(g[hit[0]]) - lse_i)) if len(hit) else 0.0))
        return out

    def _picks_tp(self, logits: torch.Tensor, positions: list[int], samplings: list) -> list[tuple[int, float]]:
        """Two ranks: each row's keyed draft and probability from the draft head's gathered candidates."""

        w, n = self.w, len(positions)
        if all(_gathered_fits(s) for s in samplings):
            chosen, probs = choose_gathered_streams(w, self.mbuf.cand_all, n, list(range(n + 1)),
                                                    [[p] for p in positions], samplings, with_prob=True)
            return [(c[0], p[0]) for c, p in zip(chosen, probs)]
        out = []
        for i, (pos, smp) in enumerate(zip(positions, samplings)):
            toks, probs = tp_sample_rows(w, logits[i:i + 1], [pos], smp, offset=int(w.meta["vocab_offset"]),
                                         id_map=w.draft_ids, with_prob=True)
            out.append((toks[0], probs[0]))
        return out

    def finish(self, done: list[Stream]) -> None:
        """Drop finished streams; a slot whose prompt state is kept stays with it, the rest are free again."""

        if self.link is not None and done:
            self.link.send(["finish", [s.sid for s in done]])
        for s in done:
            self.held.pop(s.sid, None)
            if getattr(self, "spec", None) is not None:      # (host tests run this method on a bare instance)
                self.traces.pop(s.sid, None)
            self.streams.pop(s.sid, None)
            if getattr(self, "rings", None):
                self._release_ring(s.sid)
            if not any(k[1] is s.st for k in self.kept) and all(f is not s.st for f in self.free):
                self._shrink(s.st)
                self.free.append(s.st)

    def drop(self) -> list[Stream]:
        if self.link is not None:
            self.link.send(["drop"])
        live = [s for s in self.streams.values() if not s.done] + self.filling
        self.filling, self.fills = [], {}
        for s in live:
            self.streams.pop(s.sid, None)
            self.held.pop(s.sid, None)
            if getattr(self, "spec", None) is not None:      # (host tests run this method on a bare instance)
                self.traces.pop(s.sid, None)
            if getattr(self, "rings", None):
                self._release_ring(s.sid)
            self._drop_kept(s.st)
            self._shrink(s.st)
            self.free.append(s.st)
        return live


def _tensors(st: State):
    for value in vars(st).values():
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, torch.Tensor):
                yield v
            elif hasattr(v, "__dict__"):                  # scratch and KV cache objects, the MTP head's too
                yield from (t for t in vars(v).values() if isinstance(t, torch.Tensor))
