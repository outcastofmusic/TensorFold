"""MTP draft depth by live stream count under --parallel (TENSORFOLD_DRAFT_DEPTHS, off by default).

A deep chain pays while one stream owns the GPU: its verify rows cost little next to the weights read. With eight
streams every drafted row joins a wide verify, and rejected rows cost real time. sfxnz's Qwen4 runs draft 7 at 1-2
streams, 3 at 3-4 and 2 at 5-8; Atlas drafts 7 at 1 and 3 at 4 (ideas only, AGPL and no license). The table caps an
MTP chain's depth by the number of streams decoding in the round. Drafts only propose, so replies do not change.
"""

from __future__ import annotations

import os
from itertools import pairwise

ENV = "TENSORFOLD_DRAFT_DEPTHS"
MOST = 15                # engine.MAX_DEPTH: a verify window of at most 16 rows


def read() -> tuple[tuple[int, int], ...]:
    """TENSORFOLD_DRAFT_DEPTHS (unset or empty: none, the fixed depth): ``STREAMS:DEPTH`` pairs, "1:7,3:3,5:2" drafts up
    to 7 MTP tokens a round while 1-2 streams decode, 3 at 3-4 and 2 from 5. A malformed value stops the start."""

    value = os.environ.get(ENV, "").strip()
    return parse(value) if value else ()


def parse(value: str) -> tuple[tuple[int, int], ...]:
    """``STREAMS:DEPTH,...`` -> ((streams, depth), ...): the first pair from 1 stream, stream counts rising strictly,
    depths 1 to MOST (a stream that drafts nothing would leave the MTP head's cache behind its rows); anything else
    raises ValueError naming the rule."""

    def bad(why: str) -> ValueError:
        return ValueError(f"{ENV}: {why}, as in 1:7,3:3,5:2; not {value!r}")

    pairs = []
    for part in value.split(","):
        streams, colon, depth = part.strip().partition(":")
        if not colon or not streams.isdecimal() or not depth.isdecimal():
            raise bad("STREAMS:DEPTH pairs")
        pairs.append((int(streams), int(depth)))
    if pairs[0][0] != 1 or any(b[0] <= a[0] for a, b in pairwise(pairs)):
        raise bad("stream counts from 1, rising strictly")
    if any(not 1 <= d <= MOST for _, d in pairs):
        raise bad(f"depths of 1 to {MOST}")
    return tuple(pairs)


def depth_for(table, streams: int) -> int:
    """The depth ``table`` gives a round of ``streams`` decoding streams (at least one)."""

    return next(d for n, d in reversed(table) if max(1, streams) >= n)


def most(table) -> int:
    """The deepest chain the table allows: the depth buffers and graphs are sized for."""

    return max(d for _, d in table)


def text(table) -> str:
    """The table as the boot line names it: "7 at 1-2, 3 at 3-4, 2 from 5 streams"."""

    spans = []
    for (n, d), nxt in zip(table, list(table[1:]) + [None]):
        hi = None if nxt is None else nxt[0] - 1
        span = f"from {n}" if hi is None else f"at {n}" if hi == n else f"at {n}-{hi}"
        spans.append(f"{d} {span}")
    return ", ".join(spans) + " streams"
