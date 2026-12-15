"""A lone stream's graph slot, with cache-pointer invalidation and deferred recurrence commits."""

from __future__ import annotations

import time

import torch

from tensorfold.cuda.kernels import gdn
from tensorfold.cuda.logprobs import capture
from tensorfold.cuda.streams import Stream, accept

from .decode import absorb, Engine, draft, draft_cut
from .forward import commit
from .state import Buffers


def solo(w, st, capacity, depth, pbuf, copy_rows: int = 0):
    """The graph slot's engine: graphs up to an MTP window's rows, buffers that also hold a copy's (eager) window."""
    from .graphs import Graphs

    if any(getattr(layer.moe.experts, "capturable", True) is False for layer in w.layers):
        return None
    rows = max(8, depth + 1)
    e = object.__new__(Engine)
    e.w, e.capacity, e.rows, e.prefill_rows = w, capacity, max(rows, copy_rows), pbuf.rows
    e.graph_rows = rows
    e.kv_dtype, e.st = st.kv_dtype, st
    e.buf = Buffers(w, e.rows, capacity, moe_prefill=True)     # the serial engine and shared rounds use these bits
    e.mbuf, e.pbuf = Buffers(w, e.rows, capacity), pbuf
    e.graphs = Graphs(e, max_rows=rows)
    return e


def _held(g) -> int:
    return len(g.main) + len(g.mtp)


class Alone:
    def _state_changed(self, st) -> None:
        """Drop graphs before reallocating a slot: graph pointers must never outlive its cache geometry."""

        if self.planning or self.solo is None:
            return
        parked = self.__dict__.get("parked", {})
        if st is self.solo.st:
            self._log_drop(self.solo.graphs, "its caches resized")
            self.solo.graphs = self._new_graphs()
        elif id(st) in parked:
            self._log_drop(parked.pop(id(st)), "a parked slot's caches resized")

    def _new_graphs(self):
        """An empty graph set for the slot, in the pool its first set records into (graphs replay one at a time)."""

        from .graphs import Graphs

        return Graphs(self.solo, max_rows=self.solo.graph_rows, pool=self.solo.graphs.pool)

    def _log_drop(self, g, why: str) -> None:
        if _held(g):
            print(f"[tensorfold] lone graph slot: {_held(g)} graphs dropped, {why}", flush=True)

    def _repoint(self, st) -> None:
        """The graph slot becomes ``st``, where kept prompt states fill every spare slot. The old slot's graphs wait
        in ``parked`` until it is the graph slot again or resizes, and ``st`` takes back any it left there. Before,
        each re-point dropped every graph (25 of 25 requests, EXL3 at --parallel 4, cc097995)."""

        parked = self.__dict__.setdefault("parked", {})
        if _held(self.solo.graphs):
            parked[id(self.solo.st)] = self.solo.graphs
        self.solo.st = st
        self.solo.graphs = parked.pop(id(st), None) or self._new_graphs()
        print(f"[tensorfold] lone graph slot re-pointed: {_held(self.solo.graphs)} graphs ready, "
              f"{len(parked)} slots parked", flush=True)

    def _solo_ready(self, s) -> bool:
        """Whether ``s`` would run through graphs already recorded: it is in the graph slot, the slot holds no kept
        state or a spare can take it, or its own slot's set is parked. Otherwise the lone round would re-point to an
        empty set and record each window size mid-reply (about 0.155 s a recording): on C1 the JSON reply that met
        two re-points ran at 74 tok/s against 109-114 on the shared rounds (notes tf-runs/integration-1214/c1split),
        so the shared rounds take it."""

        target = self.solo.st
        if s.st is target or id(s.st) in self.__dict__.get("parked", {}):
            return True
        if not any(k[1] is target for k in self.kept):
            return True
        return any(f is not target and f is not s.st for f in self.free)

    def _flush(self, s) -> None:
        """Materialize the shared round's deferred recurrent rows before a graph reads or copies the slot."""

        rows = self.held.pop(s.sid, [])
        if not rows:
            return
        if self.planning:
            self.actions.append(["flush", s.sid])
            return
        sc, st = self.gdn, s.st
        parity = 1 - sc.parity
        if not sc.lin:
            return
        k, v, g, beta = [[getattr(sc, name)[parity, li] for li in range(sc.lin)]
                         for name in ("k", "v", "g", "beta")]
        ptrs = gdn.replay_table(k, v, g, beta, [[st.rec[st.cur[li], li] for li in range(sc.lin)]])
        table = gdn.to_device(ptrs, torch.int64, self.w.device)
        kept = gdn.to_device(rows, torch.int32, self.w.device).view(1, -1)
        counts = gdn.to_device([len(rows)], torch.int32, self.w.device)
        gdn.replay(table, sc.lin, 1, kept, counts, k[0], v[0], in_place=True)

    def _relocate_kept(self, target, avoid) -> bool:
        """Move all graph-slot keeps into spare rows without eviction; plans record the same copy and ownership move."""

        spare = next((f for f in self.free if f is not target and f is not avoid), None)
        if spare is None:
            return False
        size = target.capacity
        if spare.capacity != size:
            self._shrink(spare, release=True)    # back to its first rows (a no-op when already there)
            need = spare.cache_bytes(size) - spare.cache_bytes() + spare.layer_bytes(size)
            if not self.memory_gate.fits(need):
                return False
            self.memory_gate.take(spare.resize(size))
        spare.copy_from(target)
        self.free = [f for f in self.free if f is not spare]
        self.kept = [(ids, spare if st is target else st, snap, tail) for ids, st, snap, tail in self.kept]
        if self.planning:
            self.actions.append(["kept", self._index(target), self._index(spare)])
        return True

    def _move_to_solo(self, s) -> None:
        """Copy a lone stream into the graph slot after committing its pending rows and matching cache sizes."""

        target, old = self.solo.st, s.st
        self._flush(s)
        if any(k[1] is target for k in self.kept) and not self._relocate_kept(target, old):
            # preserve both prefix chains instead of evicting a kept slot
            if self.planning:
                self.solo.st = old
                self.actions.append(["solo", self._index(old)])
            else:
                self._repoint(old)
            return
        self._drop_kept(target)
        self.free = [f for f in self.free if f is not target]
        self._shrink(target)
        if not self._grow(target, old.capacity, alone=True):
            raise RuntimeError("the lone stream's graph slot cannot hold its existing cache")
        target.copy_from(old)
        s.st = target
        if not any(k[1] is old for k in self.kept) and all(f is not old for f in self.free):
            self._shrink(old)
            self.free.append(old)

    def _solo_round(self, s: Stream) -> list[Stream]:
        """Verify a lone stream through its graphs, commit accepted rows and draft the next chain."""

        e, st = self.solo, s.st
        tokens = [s.out[-1]] + list(s.drafts)
        R = len(tokens)
        t0, context = time.perf_counter(), st.pos
        logits = e.forward(tokens)
        rows = e.sample(logits[:R], [st.pos + 1 + r for r in range(R)], s.sampling)
        path, end = accept(tokens, list(range(-1, R - 1)), rows, s.count - len(s.out), self._ends(s))
        if s.probabilities is not None:
            capture(logits, [tokens[r] for r in path[1:]] + [end],
                    [st.pos + 1 + r for r in path], s.probabilities, rows=path)
        commit(self.w, st, e.buf, R, len(path))
        if s.sid in getattr(self, "rings", {}):
            self.rings[s.sid].append(e.buf.taps[:len(path)])
        if self.spec is not None:            # alone on the GPU: the round's clock prices its rows
            ms = (time.perf_counter() - t0) * 1e3
            probs, steps, draft_ms, _ = self.traces.pop(s.sid, ([], 1, 0.0, True))
            if R == 1:
                self.spec.plain_round(context, ms + draft_ms, timed=True)
            else:
                self.spec.verified(context, probs, R, len(path) - 1, timed=True, verify_ms=ms,
                                   draft_ms=draft_ms, steps=steps)
        s.committed.extend(tokens[:len(path)])
        s.counted(R)
        if s.drafters is not None and R > 1:
            s.by_drafter(s.drafter, R - 1, len(path) - 1)
        if s.drafter == "copy" and R > 1:
            s.copies.verified(R - 1, len(path) - 1)
        new = [tokens[r] for r in path[1:]] + [end]
        last = len(s.out) + len(new) >= s.count or end in self._ends(s)
        if (last and getattr(self, "end_anchor", False) and not s.transient and s.splice is None
                and st.image_positions is None):
            n = len(path)                                # the reply's end, kept as a prompt state (multi._keep_end)
            if st.mtp_drafted:
                st.set_mtp_len(st.mtp_len - st.mtp_drafted)
                st.mtp_drafted = 0
            if n > 1:
                absorb(e, e.buf.streams[:n - 1], rows[:n - 1])
            if st.mtp_len == st.pos - 1:
                self._remember(list(s.prompt) + list(s.committed), st, st.snapshot(), e.buf.streams[n - 1:n].clone(),
                               s.cache_salt)
        s.drafts, s.drafter = [], "mtp"
        room = min(self._depth_now(), s.count - len(s.out) - len(path))
        if s.copies is not None:                         # the copy index sees the round's tokens before the next draft
            s.copies.extend(new)
        if not last and room > 0:
            copied = s.copies.chain(s.count - len(s.out) - len(path)) if s.copies is not None else []
            t = time.perf_counter()
            if copied:                                   # copy drafts; the MTP cache still absorbs the kept rows
                absorb(e, e.buf.streams[:len(path)], rows[:len(path)])
                s.drafts, s.drafter = copied, "copy"
                probs, steps = [], 1
            elif getattr(self, "drafter", None) is not None and self.spec is None:
                absorb(e, e.buf.streams[:len(path)], rows[:len(path)])     # the MTP cache keeps every row
                self._dflash(s, rows[len(path) - 1], s.count - len(s.out) - len(path))
            elif self.spec is None:
                s.drafts = draft(e, e.buf.streams[:len(path)], rows[:len(path)], st.pos + 1, room, s.sampling,
                                 self.confidence)
            else:
                s.drafts, probs, steps = draft_cut(e, e.buf.streams[:len(path)], rows[:len(path)], st.pos + 1,
                                                   room, s.sampling, self.spec)
            if self.spec is not None:
                self.traces[s.sid] = (probs, steps, (time.perf_counter() - t) * 1e3, True)
        s.take(new, self._ends(s))
        return [s] if s.done else []
