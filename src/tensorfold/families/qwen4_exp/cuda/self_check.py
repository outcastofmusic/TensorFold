"""A load-time check that every verify width gives the one-row decode step's bits on this GPU (TENSORFOLD_SELF_CHECK=1).

Drafting is exact only because a verify window's row r holds the same logits, bit for bit, as the one-row step at that
position. The CUDA tests prove it on a tiny random model; this check proves it for the loaded weights and kernels:
decode ``steps`` tokens greedily one row at a time, recording each row, then replay the same tokens from the same
start in windows of each width and compare every row with ``torch.equal``. A difference names the width and the row.
Each width is then replayed again as rounds that reject a draft: a window ends in a wrong token after ``kept`` right
ones, commits only those, and the next window starts where it did, so a rollback that keeps a rejected row's state
shows in the rows after it.
The engine then serves every request without drafts (``draft=False``), which is the serial reference.

The idea comes from TandemLLM's load-time self-check (AGPL-3.0); this is an independent implementation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from tensorfold.env_flags import flag

ENV = "TENSORFOLD_SELF_CHECK"
PROMPT = [9707, 11, 1879, 13, 1096, 374, 264, 1273, 315, 279, 4479, 1849, 594, 1555, 29136, 13]


def enabled() -> bool:
    return flag(ENV)


def overrides() -> tuple[list[int], int]:
    """(prompt ids, steps): TENSORFOLD_SELF_CHECK_IDS names a JSON list of token ids to check from in place of
    ``PROMPT``, and TENSORFOLD_SELF_CHECK_STEPS a step count, the larger of it and the widths' own wins. A difference
    a real reply meets deep in its context needs both (C1's chat prompt, rows 42-234, 15 Dec)."""

    import json
    import os

    path = os.environ.get(ENV + "_IDS", "").strip()
    steps = os.environ.get(ENV + "_STEPS", "").strip()
    if steps and not steps.isdecimal():
        raise ValueError(f"{ENV}_STEPS: a step count, not {steps!r}")
    if not path:
        return PROMPT, int(steps or 0)
    with open(path) as f:
        ids = json.load(f)
    if not ids or not all(isinstance(i, int) for i in ids):
        raise ValueError(f"{ENV}_IDS: {path} holds no list of token ids")
    return ids, int(steps or 0)


@torch.no_grad()
def check_widths(start: Callable[[], int], window: Callable[..., torch.Tensor], *, widths: Iterable[int],
                 steps: int = 32) -> dict:
    """``start()`` empties the state, prefills the check's prompt and returns its first token; ``window(tokens,
    keep)`` verifies ``tokens``, commits the first ``keep`` (all when None) and returns their logit rows. Greedy
    one-row steps set the reference."""

    tok = start()
    fed, ref = [], []
    for _ in range(steps):
        row = window([tok])[0]
        fed.append(tok)
        ref.append(row.clone())
        tok = int(row.argmax())
    checked, bad = 0, None
    for width in widths:
        start()
        for at in range(0, steps - width + 1, width):
            rows = window(fed[at:at + width])
            for r in range(width):
                checked += 1
                if bad is None and not torch.equal(rows[r], ref[at + r]):
                    bad = {"width": int(width), "kept": int(width), "row": r, "position": at + r}
        if bad is not None:
            break
        start()
        at, n = 0, 0
        while at + width <= steps:
            keep = 1 + n % (width - 1) if width > 1 else 1      # every rollback size in turn
            wrong = fed[at + keep] - 1 if fed[at + keep] > 0 else 1
            rows = window([*fed[at:at + keep], wrong, *fed[at + keep + 1:at + width]], keep)
            for r in range(keep):                               # rows past the wrong token follow another text
                checked += 1
                if bad is None and not torch.equal(rows[r], ref[at + r]):
                    bad = {"width": int(width), "kept": keep, "row": r, "position": at + r}
            at, n = at + keep, n + 1
        if bad is not None:
            break
    return {"ok": bad is None, "steps": steps, "rows_checked": checked, "first_diff": bad}


def engine_windows(e, prompt: list[int] = PROMPT):
    """(start, window) over a one-stream ``Engine`` (its graphs when it has them)."""

    from .decode import prefill
    from .forward import commit

    def start() -> int:
        e.reset()
        return prefill(e, prompt, None, mtp=False)

    def window(tokens: list[int], keep: int | None = None) -> torch.Tensor:
        rows = e.forward(tokens)[:len(tokens)].clone()
        commit(e.w, e.st, e.buf, len(tokens), len(tokens) if keep is None else keep)
        return rows

    return start, window


def multi_windows(dec, prompt: list[int] = PROMPT, steps: int = 128):
    """(start, window, release) over a ``MultiDecoder``'s shared-round path (``compute`` with the multi-stream
    DeltaNet and attention steps, recurrent rows folded in the next round), on a free slot with room for a check of
    ``steps``; ``release`` empties it."""

    from . import attn_multi, gdn_multi
    from .decode import prefill
    from .forward import commit, compute, stage
    from .multi import _slot

    st = dec.free[-1]
    held: list[list[int]] = [[]]

    def start() -> int:
        if not dec._grow(st, len(prompt) + 2 * steps, alone=True):
            raise RuntimeError("no memory for the self-check's slot")
        held[0] = []
        e = _slot(dec.w, st, dec.buf, dec.mbuf, dec.pbuf, dec.capacity, dec.prefill_rows)
        return prefill(e, prompt, None, mtp=False)

    def window(tokens: list[int], keep: int | None = None) -> torch.Tensor:
        keep = len(tokens) if keep is None else keep
        segs = stage(dec.w, dec.buf, [(st, list(tokens))])
        tables = dec.buf.gdn_tables = gdn_multi.Tables(dec.w, dec.gdn, segs, [held[0]])
        dec.buf.attn_step = attn_multi.Step(dec.w, segs, mtp=False)
        try:
            rows = compute(dec.w, segs, dec.buf)[:len(tokens)].clone()
        finally:
            dec.buf.gdn_tables = dec.buf.attn_step = None
        held[0] = gdn_multi.keep(tables, [keep])[0]
        commit(dec.w, st, dec.buf, len(tokens), keep, at=0, states=False)
        return rows

    def release() -> None:
        dec._shrink(st)

    return start, window, release


def _state_tensors(st) -> dict[str, torch.Tensor]:
    """A slot's committed state by name: what a request that resumes it reads."""

    pos, n, r = st.pos, st.mtp_len, st.ratio
    out = {"rec": st.rec[st.cur[0] if st.cur else 0], "conv": st.conv, "ple_tail": st.ple_tail}
    for i, cache in enumerate(st.kc):
        out[f"k{i}"], out[f"v{i}"] = cache.k[:pos], cache.v[:pos]
        if cache.quantized:
            out[f"ks{i}"], out[f"vs{i}"] = cache.ks[:pos], cache.vs[:pos]
        out[f"ikc{i}"], out[f"pooled{i}"] = st.ikc[i][:pos], st.pooled[i][:pos // r]
    if hasattr(st, "mtp_kc"):
        out["mtp_k"], out["mtp_v"] = st.mtp_kc.k[:n], st.mtp_kc.v[:n]
        out["mtp_ikc"], out["mtp_pooled"] = st.mtp_ikc[:n], st.mtp_pooled[:n // r]
    return out


@torch.no_grad()
def check_resume(dec, prompt: list[int] = PROMPT, steps: int = 32) -> dict:
    """A prompt sent twice, each request alone, on ``dec`` as it serves: the second resumes the first's kept prompt
    end (all but its last token). Its state after the prompt must equal the cold one's bit for bit, and its greedy
    drafted reply of ``steps`` tokens the cold reply. A difference names the first state tensor that differs (C1's
    chat prompt replied otherwise warm and alone, 15 Dec, tf-runs/integration-1214/chatprobe)."""

    from tensorfold.cuda.streams import Stream

    salts = ("tensorfold-self-check-a", "tensorfold-self-check-b")

    def run(count: int, salt: str):
        out: list[int] = []
        s = Stream(list(prompt), count, None, emit=out.extend, stop_eos=False)
        s.cache_salt = salt
        dec.admit(s)
        state = None
        while dec.live():
            done = dec.round()
            if state is None and any(x is s for x in done):
                state = {k: v.clone() for k, v in _state_tensors(s.st).items()}
                state["pos"], state["mtp_len"] = s.st.pos, s.st.mtp_len
            dec.finish(done)
        if s.error is not None:
            raise s.error
        return s.cached, out, state

    try:
        c_cached, c_first, cold = run(1, salts[0])
        w_cached, w_first, warm = run(1, salts[0])
        diff = None
        for name in ("pos", "mtp_len"):
            if diff is None and cold[name] != warm[name]:
                diff = {"tensor": name, "cold": cold[name], "warm": warm[name]}
        for name, t in cold.items():
            if diff is None and isinstance(t, torch.Tensor) and not torch.equal(t, warm[name]):
                bad = (t.float() != warm[name].float()).nonzero()
                diff = {"tensor": name, "first_index": bad[0].tolist() if len(bad) else None,
                        "count": int(len(bad)), "of": int(t.numel())}
        _, c_reply, _ = run(steps, salts[1])
        r_cached, w_reply, _ = run(steps, salts[1])
        first = next((i for i, (a, b) in enumerate(zip(c_reply, w_reply)) if a != b), None)
        return {"ok": diff is None and c_reply == w_reply and c_first == w_first and w_cached == len(prompt) - 1,
                "cached": [c_cached, w_cached, r_cached], "first_token_equal": c_first == w_first,
                "state_diff": diff, "reply_diff_at": first, "steps": steps}
    finally:
        for ids, st, snap, _ in list(dec.kept):         # the check's slots go back empty
            if snap.get("cache_salt") in salts:
                dec._drop_kept(st)
                if all(f is not st for f in dec.free):
                    dec._shrink(st)
                    dec.free.append(st)


__all__ = ["ENV", "PROMPT", "check_resume", "check_widths", "enabled", "engine_windows", "multi_windows",
           "overrides"]
