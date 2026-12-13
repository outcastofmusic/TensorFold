"""Select and retain prompt prefixes without consuming a longer chain when a spare slot can hold a copy.

A request's ``cache_salt`` (the HMAC the server keeps of it) marks the states its prompt keeps, under ``SALT`` in each
kept snapshot. A lookup finds only states with the request's salt, and an unsalted request only unsalted ones
(upstream TensorFold #3222, #4504). Every state on one slot carries one salt: a salted request takes a free slot or one
whose state it resumes, and a slot freed for reuse drops its states first."""

SALT = "cache_salt"


def salt_of(snap: dict) -> str | None:
    return snap.get(SALT)


def marked(snap: dict, salt: str | None) -> dict:
    """``snap`` carrying ``salt``. A snapshot is made for one request, so the salt is written into it; one that
    carries another salt is copied instead (no path makes one, by the slot rule above)."""

    if snap.get(SALT) == salt:
        return snap
    if SALT not in snap:
        snap[SALT] = salt
        return snap
    return {**{k: v for k, v in snap.items() if k != SALT}, **({SALT: salt} if salt is not None else {})}


def unsalted(kept):
    """The kept entries a disk store may write: a salted state stays in memory."""

    return [k for k in kept if salt_of(k[2]) is None]


def longest(kept, prompt, busy=(), salt: str | None = None):
    """The kept entry of the longest strict prefix of ``prompt`` with ``salt`` whose slot is not ``busy``, or None."""

    return max((k for k in kept if id(k[1]) not in busy and len(k[0]) < len(prompt) and salt_of(k[2]) == salt
                and prompt[:len(k[0])] == k[0]), key=lambda k: len(k[0]), default=None)


def _longer(kept, entry):
    return any(k[1] is entry[1] and len(k[0]) > len(entry[0]) for k in kept)


def slot_for(owner, prompt: list[int], reuse: bool, salt: str | None = None):
    """Copy a fork into spare capacity; otherwise retain the released idle-slot and memory-pressure behavior."""

    busy = owner._busy()
    best = longest(owner.kept, prompt, salt=salt) if reuse else None
    fork = best is not None and (id(best[1]) in busy or _longer(owner.kept, best))
    if fork:
        if owner.free:
            spare = owner.free.pop()
            try:
                if owner._grow(spare, len(prompt) + owner.depth + 2, protect=best[1]):
                    spare.copy_prefix(best[1], len(best[0]), best[2]["mtp_len"])
                    return spare, {"state": best[2], "tail": best[3]}, len(best[0])
            except Exception:
                owner.free.append(spare)
                owner._shrink(spare, force=True)
                raise
            owner.free.append(spare)
        best = longest(owner.kept, prompt, busy, salt) if reuse else None
        if best is not None and owner.free and _longer(owner.kept, best):
            best = None
    if best is not None:
        n = len(best[0])
        owner.kept = [k for k in owner.kept if k[1] is not best[1]
                      or len(k[0]) <= n and best[0][:len(k[0])] == k[0]]
        return best[1], {"state": best[2], "tail": best[3]}, n
    if not owner.free:
        idle = next((k[1] for k in owner.kept if id(k[1]) not in busy), None)
        if idle is None:
            raise RuntimeError("no free stream slot")
        owner._drop_kept(idle)
        owner.free.append(idle)
    return owner.free.pop(), None, 0


def _superseded(kept) -> int:
    """The entry to give up over the cap: the oldest one between its slot's shortest and longest, else the oldest.

    A slot's shortest entry is its system block's end, which a new conversation resumes from, and its longest is the
    conversation's latest turn. Only a regenerated or edited earlier turn resumes from one between them.
    """
    for i, (ids, st, _, _) in enumerate(kept):
        lengths = [len(k[0]) for k in kept if k[1] is st]
        if min(lengths) < len(ids) < max(lengths):
            return i
    return 0


def remember(owner, ids, st, snap, tail, salt: str | None = None) -> None:
    """Keep each slot's prefix chain under ``salt``, returning displaced idle slots to the free list."""

    snap = marked(snap, salt)
    same = [k for k in owner.kept if k[0] == ids and salt_of(k[2]) == salt]
    gone = [k[1] for k in same]
    owner.kept = [k for k in owner.kept if all(k is not d for d in same)] + [(ids, st, snap, tail)]
    while len(owner.kept) > owner.keep:
        gone.append(owner.kept.pop(_superseded(owner.kept))[1])
    busy = owner._busy()
    for old in gone:
        if old is not st and id(old) not in busy and all(k[1] is not old for k in owner.kept) and \
                all(f is not old for f in owner.free):
            owner.free.append(old)
