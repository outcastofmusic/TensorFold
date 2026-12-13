"""Prompt pieces within Flash Next rounds, including the exact kept prompt end and first sampled token."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from tensorfold.cuda.kernels.gdn import MARKS
from tensorfold.cuda.logprobs import capture, prompt_rows
from tensorfold.cuda.streams import Stream
from tensorfold.env_flags import flag

from . import image_rows
from .copy_drafts import CopyIndex
from .decode import (_gathered_fits, absorb, cap_points, choose_gathered, entry_end, draft, draft_cut,
                     tp_sample_rows)
from .forward import Cut, commit, compute, cut_snapshot, read_ahead, stage
from .mtp import mtp_compute, mtp_stage
from .state import CAND, ENDS
from .multi_tp import OutOfStep
from .prompt_plan import pass_limit, piece_rows

PASS_MIN = 512
FILL_GUARD = 8
AHEAD = 2               # idle prompt passes whose n-gram rows are read while the current one runs
# (TF_NGRAM_READ_AHEAD=0: none, each pass reads its rows at ``stage``)


class PromptPasses:
    def _fill(self) -> list[Stream]:
        """Prompt passes over the filling prompts, oldest first, packed to the pass's rows."""

        ended: list[Stream] = []
        while self.filling:
            ended += self._pass()
            if any(not x.done and not x.waiting for x in self.streams.values()) or self._waiting_request():
                break
        return ended

    def _pass_rows(self) -> int:
        """A round's prompt rows: its decode (a round alone) takes ``share`` of the pass's time, by the last rounds.
        An idle pass narrows with ``piece_rows`` by the rows every filling prompt has left."""

        live = any(not s.done for s in self.streams.values())
        rows = self.prefill_rows if live else piece_rows(
            self.prefill_rows, sum(len(s.prompt) - self.fills[s.sid][2] for s in self.filling))
        return pass_limit(rows, live, self.share, self.round_s, self.row_s, PASS_MIN, getattr(self, "gap_s", 0.0))

    def _waiting_request(self) -> bool:
        """Both ranks use the leader's sampled arrival decision; one GPU reads its queue directly."""

        paired = getattr(self, "link", None) is not None or getattr(self, "follower", None) is not None
        return self.fill_yield if paired else self.arrived()

    def _timed(self, seconds: float, rows: int) -> None:
        """A round's wall time: a round alone updates its estimate, a round with a pass the seconds a row adds."""

        if rows:
            extra = max(0.0, seconds - (self.round_s or 0.0)) / rows
            self.row_s = extra if self.row_s is None else 0.7 * self.row_s + 0.3 * extra
        else:
            self.round_s = seconds if self.round_s is None else 0.7 * self.round_s + 0.3 * seconds

    def _order(self) -> list[Stream]:
        """Order overdue prompts first, then foreground, fewest rows left and stable arrival order."""

        def key(s: Stream):
            passed = self.passed.get(s.sid, 0)
            due = passed >= FILL_GUARD
            return (not due, -passed if due else 0, s.background, len(s.prompt) - self.fills[s.sid][2])

        return sorted(self.filling, key=key)                         # stable: ties keep arrival order

    def _note_passed(self, pieces) -> None:
        """Count a pass against every filling prompt it left out; one it took starts over."""

        took = {s.sid for s, _, _ in pieces}
        for s in self.filling:
            self.passed[s.sid] = 0 if s.sid in took else self.passed.get(s.sid, 0) + 1
        for sid in [k for k in self.passed if k not in {s.sid for s in self.filling}]:
            del self.passed[sid]

    def _pieces(self, rows: int | None = None) -> list[tuple[Stream, int, int]]:
        """The next pass: rows from the filling prompts, oldest first, up to ``rows`` and ENDS ending prompts.

        Admission counts one new kept state a slot a pass. A piece keeps one, and the slots no other filling prompt
        holds let a piece keep up to MARKS, which its DeltaNet chains leave as they pass; the next point ends it.
        """

        pieces, room = [], self._pass_rows() if rows is None else rows
        spare = len(self.slots) - len(self.filling)
        for s in self._order():
            e, mtp, start, _ = self.fills[s.sid]
            n = min(len(s.prompt) - start, room)
            marks = max(1, min(MARKS, 1 + spare))
            # _points without the slot, so a plan's shadow slots cut the same pieces: stops mean a drafting text prompt
            end, points = (cap_points(start, start + n, [*e.stops, entry_end(s.prompt)], marks) if e.stops
                           else (start + n, []))
            n = end - start
            ends = sum(1 for x, a, k in pieces if a + k == len(x.prompt))
            if n == 0 or (start + n == len(s.prompt) and ends == ENDS):
                break
            pieces.append((s, start, n))
            room -= n
            spare -= max(0, len(points) - 1)
        return pieces

    def _pass(self) -> list[Stream]:
        """One prompt pass alone; prompts that end sample their first token, draft and join the rounds."""

        expected = None if self.pass_plan is None else self.pass_plan[self.pass_index]
        pieces = self._pieces(None if expected is None else sum(n for _, _, n in expected))
        self._note_passed(pieces)
        if expected is not None:
            if [[s.sid, a, n] for s, a, n in pieces] != expected:
                raise OutOfStep("a prompt pass differs from the agreed round")
            self.pass_index += 1
        t0 = time.perf_counter()
        try:
            segs = stage(self.w, self.pbuf, [(s.st, s.prompt[a:a + n]) for s, a, n in pieces])
            ends, cuts = self._end_rows(pieces, segs), self._cuts(pieces, segs)
            logits = compute(self.w, segs, self.pbuf, logits=bool(ends), ends=ends, cuts=cuts,
                             score=self._scored(pieces, segs))
            self._read_ahead(pieces)                     # after the launches, before commit clears ple_last
            heads = logits[:len(ends)].clone() if ends else None
            candidates = self._prompt_candidates(len(ends))
            lasts = self._absorb(pieces, segs, cuts)
        except Exception as exc:                         # noqa: BLE001  (these requests fail, the others go on)
            return self._failed(pieces, exc)
        if not self.converged and pieces:
            rows = sum(n for _, _, n in pieces)
            extra = max(0.0, time.perf_counter() - t0) / max(1, rows)
            self.row_s = extra if self.row_s is None else 0.7 * self.row_s + 0.3 * extra
        return self._joined(pieces, heads, lasts, (time.perf_counter() - t0) / len(pieces), candidates)

    def _coming(self, pieces) -> list[list[tuple[Stream, int, int]]]:
        """The AHEAD idle passes after ``pieces``: the agreed plan's (two ranks), else ``_pieces`` run on a copy
        whose prompts have advanced. A pass with decode rounds live depends on their timing, so none is predicted."""

        if self.pass_plan is not None:
            by_sid = {s.sid: s for s in self.filling}
            ahead = self.pass_plan[self.pass_index:self.pass_index + AHEAD]
            return [[(by_sid[sid], a, n) for sid, a, n in plan] for plan in ahead if all(x[0] in by_sid for x in plan)]
        if any(not s.done for s in self.streams.values()):
            return []
        p = copy.copy(self)
        p.fills, p.filling, p.passed = {sid: list(f) for sid, f in self.fills.items()}, list(self.filling), dict(self.passed)
        coming = []
        for _ in range(AHEAD):                       # as _pass then _joined would: the copy's prompts move on
            for s, a, n in pieces:
                p.fills[s.sid][2] = a + n
                if a + n == len(s.prompt):
                    p.filling.remove(s)
            pieces = p._pieces() if p.filling else []
            if not pieces:
                break
            p._note_passed(pieces)
            coming.append(pieces)
        return coming

    def _read_ahead(self, pieces) -> None:
        """Read the n-gram rows of the coming idle passes on a thread while the GPU runs this one (no host sync).

        Called after ``stage``: a prompt in this pass has its rows' history in ``ple_last``, another its
        ``ple_history`` at its fill start. A wrong guess only reads rows no lookup takes."""

        if not flag("TF_NGRAM_READ_AHEAD", True) or not any(layer.ple is not None for layer in self.w.layers):
            return
        ctx, at = self.w.cfg.ngram_size - 1, {}
        for s, a, n in pieces:
            history, tokens = s.st.ple_last
            at[s.sid] = (a + n, np.concatenate([history, tokens])[-ctx:])
        for plan in self._coming(pieces):
            windows = []
            for s, a, n in plan:
                pos, history = at.get(s.sid) or (self.fills[s.sid][2], s.st.ple_history)
                if a < pos:
                    return
                tokens = np.asarray(s.prompt[a:a + n], dtype=np.int64)
                history = np.concatenate([history, np.asarray(s.prompt[pos:a], dtype=np.int64)])[-ctx:]
                windows.append((history, tokens))
                at[s.sid] = (a + n, np.concatenate([history, tokens])[-ctx:])
            read_ahead(self.w, windows)

    @staticmethod
    def _end_rows(pieces, segs) -> list[int]:
        """The pass rows that end a prompt (each gets the head)."""

        return [a1 - 1 for (s, a, n), (_, _, a1) in zip(pieces, segs) if a + n == len(s.prompt)]

    @staticmethod
    def _scored(pieces, segs) -> list:
        """The pass rows of each piece whose request asks for its prompt's log probabilities, with the sink that
        captures them (``forward._score``): pass row ``a0 + i`` is prompt row ``a + i``."""

        return [(a0, a0 + n, lambda rows, r0, s=s, a=a, a0=a0: prompt_rows(rows, s.prompt, a + r0 - a0,
                                                                          s.probabilities))
                for (s, a, n), (_, a0, _) in zip(pieces, segs) if getattr(s.probabilities, "prompt", False)]

    @staticmethod
    def _keep_at(s: Stream) -> int | None:
        """Where a drafting stream's prompt state is kept: one token before its end, which a next turn extends."""

        return entry_end(s.prompt) if s.draft and s.st.image_positions is None else None

    def _points(self, s: Stream, start: int, n: int) -> list[int]:
        """The message-start and prompt-end snapshots the prompt piece of ``n`` rows from ``start`` reaches."""

        if not s.draft or s.transient or s.st.image_positions is not None:
            return []
        return sorted({p for p in [*self.fills[s.sid][0].stops, self._keep_at(s)] if start < p <= start + n})

    def _cuts(self, pieces, segs) -> list[Cut]:
        """The kept points strictly inside the pass's pieces, which their DeltaNet chains leave as they pass."""

        return [Cut(k - a, at=a0) for (s, a, n), (_, a0, _) in zip(pieces, segs)
                for k in self._points(s, a, n) if k < a + n]

    def _absorb(self, pieces, segs, cuts=()) -> list[torch.Tensor]:
        """After a pass's forward: each prompt's last row and kept points, the MTP head's absorb, the commits."""

        lasts = [self.pbuf.streams[a1 - 1:a1].clone() for _, _, a1 in segs]
        at, points = {(cut.at, cut.row): cut for cut in cuts}, []
        for (s, a, n), (st, a0, _) in zip(pieces, segs):      # before the MTP head writes the pass's streams
            for k in self._points(s, a, n):
                row, mtp = k - a, self.fills[s.sid][1]
                mtp_len = st.mtp_len + row - 1 if mtp else st.mtp_len       # every row but the point's last
                tail = self.pbuf.streams[a0 + row - 1:a0 + row].clone() if mtp else None
                cut = at.get((a0, row))
                snap = None if cut is None else cut_snapshot(self.w, st, self.pbuf, cut, mtp_len)
                points.append((s, mtp_len, tail, snap))
        absorb = [(s.st, s.prompt[a + 1:a + n + 1], self.pbuf.streams[a0:a0 + n])
                  for (s, a, n), (_, a0, _) in zip(pieces, segs) if self.fills[s.sid][1] and a + 1 < len(s.prompt)]
        if absorb:                   # the MTP head absorbs each prompt's rows (its cache in position order)
            absorb = [(st, nxt, streams[:len(nxt)]) for st, nxt, streams in absorb]
            mtp_compute(self.w, mtp_stage(self.w, self.pbuf, absorb), self.pbuf)
            for st, nxt, _ in absorb:
                st.set_mtp_len(st.mtp_len + len(nxt))
        for (s, a, n), (st, a0, _) in zip(pieces, segs):
            commit(self.w, st, self.pbuf, n, n, at=a0)
            ring = getattr(self, "rings", {}).get(s.sid)
            if ring is not None:                         # its DFlash2 taps (multi.MultiDecoder.drafter)
                ring.append(self.pbuf.taps[a0:a0 + n])
        for s in {s.sid: s for s, *_ in points}.values():
            self.fills[s.sid][3] = []
        for s, mtp_len, tail, snap in points:            # a point that ends its piece: the state as committed
            self.fills[s.sid][3].append((snap if snap is not None else {**s.st.snapshot(), "mtp_len": mtp_len}, tail))
        return lasts

    def _failed(self, pieces, exc: Exception) -> list[Stream]:
        failed = [s for s, _, _ in pieces]
        for s in failed:
            s.error, s.done = exc, True
            self.filling.remove(s)
            self.fills.pop(s.sid)
            self._drop_kept(s.st)
        return failed                                    # finish() frees their slots

    def _prompt_candidates(self, count):
        """Keep the verify head's gathered rows before the prompt buffer is reused by the MTP absorb."""

        if self.w.comm is None or not count:
            return None
        world, width = int(self.w.meta["world"]), 2 * CAND + 1
        return self.pbuf.cand_all[:world * count * width].view(world, count, width).clone()

    def _joined(self, pieces, heads, lasts, spent: float, candidates=None) -> list[Stream]:
        """Prompts that ended sample their first token, send it, draft and join the rounds; returns those already done.

        ``spent`` is a piece's share of its pass as launched. A pass that ends a prompt waits here for its GPU work
        (the first token's read-back would anyway), and that wait counts as prefill too, as the one-stream engine's
        synchronized ``prefill_s`` does: without it the last pass's GPU time showed up as a gap before the first token.
        """

        if torch.cuda.is_available() and any(a + n == len(s.prompt) for s, a, n in pieces):
            waited = time.perf_counter()
            torch.cuda.synchronize()
            spent += (time.perf_counter() - waited) / len(pieces)
        joined, head = [], 0
        for (s, a, n), last in zip(pieces, lasts):
            s.prefill_s += spent
            e, mtp, _, kept = self.fills[s.sid]
            self.fills[s.sid][2] = a + n
            for state, tail in kept or ():               # the piece's points (_absorb), each in (a, a + n]
                self._remember(list(s.prompt[:state["pos"]]), s.st, state, tail, s.cache_salt)
            self.fills[s.sid][3] = None
            if a + n < len(s.prompt):
                continue
            self.filling.remove(s)
            self.fills.pop(s.sid)
            st, e.last_streams = s.st, last
            image_rows.finish(st)
            logits = heads[head:head + 1]
            if s.constraint is not None:                 # a reply's grammar: the first token too
                logits = s.constraint.mask(logits, None, self.w.meta.get("vocab_offset", 0))
            if self.w.comm is None:
                first = e.sample(logits, [len(s.prompt)], s.sampling)[0]
            elif _gathered_fits(s.sampling):
                gathered = candidates[:, head:head + 1].contiguous().view(-1)
                first = choose_gathered(self.w, gathered, 1, [len(s.prompt)], s.sampling)[0]
            else:
                first = tp_sample_rows(self.w, logits, [len(s.prompt)], s.sampling,
                                       offset=int(self.w.meta["vocab_offset"]))[0]
            if s.probabilities is not None:
                capture(logits, [first], [len(s.prompt)], s.probabilities)
            if s.constraint is not None:
                s.constraint.advance([first])
            if s.splice is not None:                     # a gate may replace the first token too (multi._spliced)
                _, first = self._spliced(s, [], [first], [0], first)
            head += 1
            s.context = list(s.prompt)
            s.drafts = []
            if getattr(self, "count_drafters", False) and s.drafters is None:
                s.drafters = {}
            s.started = time.perf_counter()
            self.streams[s.sid] = s
            # the client has the first token while the first drafts are made (median TTFT at --parallel 5: 4k 2.32 to
            # 2.09 s, 32k 19.01 to 18.09 s, 131k 82.47 to 82.53 s, the same tokens; tf-runs/gpu-ttft, 18 Oct)
            self._take_first(s, first)
            # every rank drafts, a stream that ended at its first token too: two ranks' MTP steps stay in step
            self._first_drafts(s, e, mtp, last, first)
            if s.done:
                joined.append(s)
        self._joined_ranks()
        return joined

    def _take_first(self, s: Stream, first: int) -> None:
        """Emit a joined stream's first token; a gate that failed on it ends the stream with that error instead, now,
        as a round's failed gate does, not after one more round."""

        if s.error is not None:
            s.done = True
        else:
            s.take([first], self._ends(s))

    def _first_drafts(self, s: Stream, e, mtp: bool, last: torch.Tensor, first: int) -> None:
        """A joined stream's copy index over its prompt and first token, and its first round's drafts."""

        copies = mtp and getattr(self, "copy", False) and s.constraint is None
        s.copies = (CopyIndex(list(s.prompt) + [first], rows=self.depth + 1, most=getattr(self, "copy_rows", None))
                    if copies else None)
        if not mtp or s.count <= 1:
            return
        st = s.st
        room = min(self._depth_now(), s.count - 1)
        copied = s.copies.chain(s.count - 1) if s.copies is not None and not s.forced else []
        if s.forced:
            absorb(e, last, [first])
            s.drafts, s.drafter = self._force(s, room), "fix"
        elif copied:                                     # the MTP cache absorbs the prompt's last row either way
            absorb(e, last, [first])
            s.drafts, s.drafter = copied, "copy"
        elif getattr(self, "spec", None) is not None:    # untimed: the prompt's pass shared this round
            s.drafts, probs, steps = draft_cut(e, last, [first], st.pos + 1, room, s.sampling, self.spec)
            self.traces[s.sid] = (probs, steps, 0.0, False)
        else:
            s.drafts = draft(e, last, [first], st.pos + 1, room, s.sampling, self.confidence)
