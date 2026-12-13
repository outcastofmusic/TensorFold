"""Concurrent CUDA requests: a ``Stream`` each, the rows a verified window keeps, and prompt ends to resume."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class Stream:
    """One request. ``emit`` receives each round's new tokens and returns True to stop the stream."""

    prompt: list[int]
    count: int                                    # tokens to produce, the first sampled one included
    sampling: Any = None
    draft: bool = True                            # False: one row a round, the serial reference
    stop_eos: bool = True                         # False: an end token does not end it (ignore_eos)
    vision: Any = None
    emit: Callable[[list[int]], bool | None] | None = None
    sid: int = 0
    st: Any = None                                # the committed model state
    snap: Any = None                              # the drafter's context
    copies: Any = None
    out: list[int] = field(default_factory=list)
    context: list[int] = field(default_factory=list)
    committed: list[int] = field(default_factory=list)     # tokens committed after the prompt, on every rank
    drafts: list[int] = field(default_factory=list)       # an MTP family's drafts for the next round
    drafter: str = "mtp"                                  # what wrote ``drafts``: "mtp", "copy" or "fix" (a gate's)
    stops: list[int] = field(default_factory=list)        # prompt positions whose states the prefill keeps
    constraint: Any = None                                # the reply's grammar (tensorfold.engine.grammar), or None
    background: bool = False                              # priority "background": after, and yielding to, the rest
    transient: bool = False                               # a one-off: keeps no prompt state, its slot frees at the end
    cache_salt: str | None = None                         # its kept states resume only requests with the same salt
    probabilities: Any = None
    carry: dict | None = None                             # the stats of the stream this one continues
    owed: list[int] = field(default_factory=list)         # a replay's tokens sent before it gave way: checked, not resent
    error: Exception | None = None                        # why a stream ended without finishing
    waiting: bool = False                                 # held out of rounds until its caches can grow
    # a gate's cut, applied before a round commits: (index in the round's new tokens, the fix) or None (call_gate.py)
    splice: Callable[[list[int]], tuple[int, list[int]] | None] | None = None
    forced: list[int] = field(default_factory=list)      # a fix's tokens still to write, the next windows' drafts
    forcing: int = 0                                      # this window's leading drafts that are a fix's tokens
    done: bool = False
    rounds: int = 0
    min_rows: int = 0
    drafted: int = 0                                      # drafted rows its rounds verified, and the ones kept
    accepted: int = 0
    # the same by drafter, {"mtp": [drafted, kept], "copy": [...]}, when the engine counts them (else None)
    drafters: dict | None = None
    cached: int = 0
    passed: int = 0                                       # prefill steps other prompts took since this one's last
    disk_tokens: int = 0                                  # of ``cached``, the tokens a state read from disk resumed
    disk_s: float = 0.0
    prefill_s: float = 0.0
    started: float = 0.0
    finished: float = 0.0

    def take(self, new: list[int], eos: Sequence[int] = ()) -> None:
        """Append a round's tokens and emit them; the stream ends at its count, an end token or a stop."""

        self.out.extend(new)
        self.context.extend(new)
        self.accepted += max(0, len(new) - 1)             # a round's kept drafts come before its own token
        fresh = list(new)
        if self.owed:                                     # a replay writes the tokens it sent before again first
            k = min(len(self.owed), len(fresh))
            if fresh[:k] != self.owed[:k]:
                self.error = RuntimeError("a background request's replay differs from the reply it sent")
            self.owed, fresh = self.owed[k:], fresh[k:]
        stop = bool(self.emit(fresh)) if self.emit is not None and fresh else False
        if self.error is not None or stop or len(self.out) >= self.count or self.out[-1] in eos:
            self.done = True
            self.finished = time.perf_counter()

    def counted(self, rows: int) -> None:
        self.rounds += 1
        self.drafted += rows - 1
        self.min_rows = rows if self.min_rows == 0 else min(self.min_rows, rows)

    def by_drafter(self, drafter: str, drafted: int, kept: int) -> None:
        """Count a verified window's drafts under the drafter that wrote them (``drafters`` set: counting is on)."""

        got = self.drafters.setdefault(drafter, [0, 0])
        got[0] += drafted
        got[1] += kept

    def stats(self) -> dict:
        own = {"prefill_s": round(self.prefill_s, 4), "decode_s": round(max(self.finished - self.started, 0.0), 4),
               "rounds": self.rounds, "drafts": self.draft, "cached": self.cached, "min_rows": self.min_rows,
               "drafted": self.drafted, "accepted": self.accepted}
        if self.drafters is not None:
            own["drafters"] = {k: list(v) for k, v in self.drafters.items()}
        if self.disk_tokens:
            own.update(disk_tokens=self.disk_tokens, disk_s=round(self.disk_s, 3))
        if self.carry is None:
            return own
        both = {k: round(self.carry[k] + own[k], 4) for k in ("prefill_s", "decode_s")}
        both.update({k: self.carry[k] + own[k] for k in ("rounds", "drafted", "accepted")})
        if "drafters" in self.carry or "drafters" in own:
            merged = {k: list(v) for k, v in self.carry.get("drafters", {}).items()}
            for k, (d, a) in own.get("drafters", {}).items():
                merged[k] = [merged.get(k, [0, 0])[0] + d, merged.get(k, [0, 0])[1] + a]
            both["drafters"] = merged
        rows = [r for r in (self.carry["min_rows"], own["min_rows"]) if r]
        return {**own, **both, "cached": self.carry["cached"], "min_rows": min(rows, default=0)}

    def continued(self) -> "Stream":
        """This stream again from its prompt, for later (as the Mac replays): what it sent is owed, not sent again."""

        return Stream(self.prompt, self.count, self.sampling, draft=self.draft, stop_eos=self.stop_eos, emit=self.emit,
                      background=self.background, transient=self.transient, probabilities=self.probabilities,
                      cache_salt=self.cache_salt,
                      carry=self.stats(), owed=[*self.out, *self.owed])


FILL_GUARD = 8      # prefill steps a queued prompt can be passed over before it goes first (upstream #2276)


def fill_order(filling: list[Stream]) -> list[Stream]:
    """Queued prompts in the order they prefill: any passed over FILL_GUARD steps (longest wait first), then
    foreground before background, then the fewest uncached rows, so a short follow-up resumed from a kept history
    does not wait behind another request's cold prompt (upstream #2276). Ties keep arrival order."""

    def key(s: Stream):
        due = s.passed >= FILL_GUARD
        return (not due, -s.passed if due else 0, s.background, len(s.prompt) - s.st.pos)

    return sorted(filling, key=key)


def took_fill(filling: list[Stream], took: list[Stream]) -> None:
    """Count a prefill step against every queued prompt it left out; one it took starts over."""

    ids = {id(s) for s in took}
    for s in filling:
        s.passed = 0 if id(s) in ids else s.passed + 1


def next_fill(filling: list[Stream]) -> Stream:
    """The queued prompt to prefill next (``fill_order``), its step counted against the others."""

    s = fill_order(filling)[0]
    took_fill(filling, [s])
    return s


def accept(tokens: Sequence[int], parents: Sequence[int], sampled: Sequence[int], room: int,
           eos: Sequence[int] = ()) -> tuple[list[int], int]:
    """The kept rows (root, then children equal to their parent's sample, <= ``room``, none past an end token)."""

    children: dict[tuple[int, int], int] = {}
    for row in range(1, len(tokens)):
        children.setdefault((parents[row], tokens[row]), row)
    path, terminal = [0], sampled[0]
    while len(path) < room and terminal not in eos:
        child = children.get((path[-1], terminal))
        if child is None:
            break
        path.append(child)
        terminal = sampled[child]
    return path, terminal


class PrefixCache:
    """Private prompt-end states by ids (never decoded rows: prefill and decode bits differ), newest last."""

    def __init__(self, keep: int = 8) -> None:
        self.keep = keep
        self.entries: list[tuple[list[int], Any, Any]] = []
        self.hit: set[tuple[int, ...]] = set()             # entries a later prompt resumed from

    def longest(self, prompt: Sequence[int]):
        """The longest entry the prompt strictly extends (one prompt token is always left to prefill), now newest."""

        best = None
        for entry in self.entries:
            ids = entry[0]
            if len(ids) < len(prompt) and list(prompt[:len(ids)]) == ids and (best is None or len(ids) > len(best[0])):
                best = entry
        return self._touch(best)

    def named(self, prompt: Sequence[int], length: int):
        """The entry holding the prompt's first ``length`` ids (a follower rank finds the leader's pick), now newest."""

        return self._touch(next((e for e in self.entries if len(e[0]) == length and list(prompt[:length]) == e[0]),
                                None))

    def _touch(self, entry):
        """A hit becomes the newest entry, so a shared system block outlives the prompts that reuse it."""

        if entry is not None:
            self.entries = [e for e in self.entries if e is not entry] + [entry]
            self.hit.add(tuple(entry[0]))
        return entry

    def add(self, ids: list[int], state: Any, snap: Any) -> None:
        """Newest last; past ``keep``, the oldest entry not resumed from since an eviction passed it goes first."""

        self.entries = [e for e in self.entries if e[0] != ids] + [(ids, state, snap)]
        while len(self.entries) > self.keep:
            self._drop(self.entries[:-1])

    def evict(self, among: list | None = None) -> bool:
        """Memory is short: drop the entry ``add`` would drop next (of ``among``); False when none is left."""

        among = self.entries if among is None else among
        if not among:
            return False
        self._drop(among)
        return True

    def _drop(self, among: list) -> None:
        # second chance: a resumed entry this eviction passes over loses its mark, so states that served one
        # conversation do not hold the slots forever (8 agents' second run reused 48% of prompt tokens, the first 77%)
        cold = next((i for i, e in enumerate(among) if tuple(e[0]) not in self.hit), None)
        if cold is None:
            gone = among[0]
        else:
            gone = among[cold]
            self.hit -= {tuple(e[0]) for e in among[:cold]}
        self.entries = [e for e in self.entries if e is not gone]
        self.hit &= {tuple(e[0]) for e in self.entries}


class KVRoom:
    """One GPU's attention-cache bytes: a grow first evicts kept entries on other buffers, least recently used."""

    def __init__(self, cache: PrefixCache, budget: int) -> None:
        self.cache, self.budget = cache, int(budget)
        # states kept outside the cache (a decision model's sessions): their attention buffers, and a call that drops
        # the least recently used of them, False once none is left
        self.others: Callable[[], list[Any]] = list
        self.release: Callable[[], bool] = lambda: False

    def __call__(self, st: Any, extra: int) -> None:
        while self.held(st) + extra > self.budget:
            if not self.cache.evict([e for e in self.cache.entries if e[1].kv is not st.kv]) and not self.release():
                return                      # only this conversation is left: the window was admitted for it

    def held(self, st: Any) -> int:
        """Bytes of every distinct attention buffer the state, the kept entries and the other kept states hold."""

        seen, total = set(), 0
        for kv in [st.kv, *(e[1].kv for e in self.cache.entries), *self.others()]:
            for pair in kv:
                for t in pair or ():
                    if t.data_ptr() not in seen:
                        seen.add(t.data_ptr())
                        total += t.untyped_storage().nbytes()
        return total
