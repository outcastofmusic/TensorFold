"""The fused QSA select's CPU side: TENSORFOLD_QSA_FUSED_TOPK and its threshold, which scratches hold group maxima,
which kernels a launch runs, and a model of the two-stage rule proving it lists a plain top-k's blocks.
tests/cuda/test_qsa_fused_kernels.py checks the kernels' bytes on the GPU."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from tensorfold.families.qwen4_exp.cuda import qsa

TOP, RATIO = 512, 4


# ---- the flag -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("on, start, want", [
    ("0", "", 0), ("0", "64", 0),                       # off: the threshold alone does nothing
    ("", "", qsa.FUSED_BLOCKS), ("1", "", qsa.FUSED_BLOCKS), ("1", "64", 64), (" 1 ", " 8192 ", 8192),
])
def test_the_fused_select_is_on_unless_turned_off_and_starts_at_flux_s_crossover(monkeypatch, on, start, want):
    monkeypatch.setenv(qsa.FUSED_ENV, on)
    monkeypatch.setenv(qsa.FUSED_FROM_ENV, start)
    assert qsa.fused_from() == want
    assert qsa.FUSED_BLOCKS * RATIO == 43008


@pytest.mark.parametrize("name, value", [
    (qsa.FUSED_ENV, "yes"), (qsa.FUSED_ENV, "2"), (qsa.FUSED_FROM_ENV, "0"), (qsa.FUSED_FROM_ENV, "-5"),
    (qsa.FUSED_FROM_ENV, "4k"),
])
def test_a_bad_value_stops_the_start(monkeypatch, name, value):
    monkeypatch.setenv(qsa.FUSED_ENV, "1")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        qsa.fused_from()


def test_the_module_reads_the_flag_once_at_import(monkeypatch):
    monkeypatch.setenv(qsa.FUSED_ENV, "1")
    monkeypatch.setenv(qsa.FUSED_FROM_ENV, "777")
    try:
        assert importlib.reload(qsa).FUSED_FROM == 777
    finally:
        monkeypatch.delenv(qsa.FUSED_ENV)
        monkeypatch.delenv(qsa.FUSED_FROM_ENV)
        importlib.reload(qsa)
    assert qsa.FUSED_FROM == qsa.FUSED_BLOCKS


@pytest.mark.parametrize("blocks, fast, groups, want", [
    (10751, True, True, False), (10752, True, True, True),               # the threshold
    (65536, True, True, True),                                           # 262,144 keys
    (qsa.MOST_GROUPS * 8, True, True, True), (qsa.MOST_GROUPS * 8 + 1, True, True, False),  # stage one's registers
    (65536, False, True, False), (65536, True, False, False),            # decode scratches, no group array
])
def test_a_launch_fuses_from_the_threshold_on_a_fast_scratch_with_groups(monkeypatch, blocks, fast, groups, want):
    monkeypatch.setattr(qsa, "FUSED_FROM", qsa.FUSED_BLOCKS)
    assert qsa.fused(blocks, fast, groups) is want


def test_off_means_no_launch_fuses_and_no_byte_is_held(monkeypatch):
    monkeypatch.setattr(qsa, "FUSED_FROM", 0)
    assert not qsa.fused(65536, True, True)
    assert qsa.group_bytes(256, 65536) == 0


def test_group_maxima_take_an_eighth_of_the_scores(monkeypatch):
    monkeypatch.setattr(qsa, "FUSED_FROM", qsa.FUSED_BLOCKS)
    assert qsa.group_bytes(256, 65536) == 256 * 8192 * 4                # 8 MiB beside 64 MiB of scores at 262k keys
    assert qsa.group_bytes(256, 65537) == 256 * 8193 * 4
    assert qsa.group_bytes(256, 10751) == 0                               # a window that never reaches the threshold
    assert qsa.group_bytes(256, 65536, fast=False) == 0


# ---- the two-stage rule, modelled on the kernels' integer steps -----------------------------------------------------

def keys(scores: np.ndarray) -> np.ndarray:
    """``_select``'s order-preserving keys of fp32 scores (NaN above +inf), as uint64."""

    bits = np.asarray(scores, dtype=np.float32).view(np.uint32).astype(np.uint64)
    neg = (bits & 0x80000000) != 0
    return np.where(neg, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def plain(scores: np.ndarray, complete: int, top: int = TOP) -> list[int]:
    """The reference: the TOP largest keys among the complete blocks, ties to lower ids, listed in block order."""

    k = keys(scores[:complete])
    order = sorted(range(complete), key=lambda b: (-int(k[b]), b))[:top]
    return sorted(order)


def kth(k: np.ndarray, ok: np.ndarray, top: int) -> int:
    """``_kth_key``: the largest t with at least ``top`` ok keys >= t, by 33 halvings."""

    lo, hi = 0, 0xFFFFFFFF
    for _ in range(33):
        mid = (lo + hi + 1) // 2
        if int(np.sum(ok & (k >= mid))) >= top:
            lo = mid
        else:
            hi = mid - 1
    return lo


def place(k: np.ndarray, b: np.ndarray, ok: np.ndarray, top: int) -> list[int]:
    """``_select``'s placement: keys above the cut, then the first equal ones in the order given."""

    cut = kth(k, ok, top)
    above, equal = ok & (k > cut), ok & (k == cut)
    need = top - int(above.sum())
    rank = np.cumsum(equal)
    chosen = above | (equal & (rank <= need))
    return b[chosen].tolist()


def group_maxima(scores: np.ndarray, complete: int, group: int = qsa.GROUP) -> np.ndarray:
    """qsa_scores.cu's group array for one row: the largest key over each ``group`` blocks, past ``complete`` as 0."""

    k = keys(scores)
    k[complete:] = 0
    ng = -(-complete // group)
    padded = np.zeros(ng * group, dtype=np.uint64)
    padded[:min(len(k), ng * group)] = k[:ng * group]
    return padded.reshape(ng, group).max(axis=1)


def fused(scores: np.ndarray, complete: int, top: int = TOP, cap: int = qsa.CAP_GROUPS,
          group: int = qsa.GROUP) -> tuple[list[int], bool]:
    """``_select_fused`` for one sparse row: (its list, whether it fell back to the tiled select)."""

    gk = group_maxima(scores, complete, group)
    ng = len(gk)
    gok = np.ones(ng, dtype=bool)
    cut_g = kth(gk, gok, top) if ng > top else 0
    cand = np.nonzero(gk >= cut_g)[0]
    if len(cand) > cap:
        return place(keys(scores[:complete]), np.arange(complete), np.ones(complete, dtype=bool), top), True
    b = (cand[:, None] * group + np.arange(group)[None, :]).reshape(-1)
    ok = b < complete
    k = keys(scores[np.minimum(b, len(scores) - 1)])
    return place(k, b, ok, top), False


def _row(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.standard_normal(n).astype(np.float32)
    if kind == "normal":
        return base
    if kind == "tied":                       # a few hundred distinct values: ties straddle the cut
        return np.floor(base * 64) / 64
    if kind == "coarse":                     # 9 values: thousands of blocks share the cut
        return np.floor(base * 2) / 2
    if kind == "flat":
        return np.zeros(n, dtype=np.float32)
    if kind == "neg_inf":                    # most blocks masked off, under TOP finite ones in short rows
        return np.where(base > 1.5, base, np.float32(-np.inf)).astype(np.float32)
    if kind == "nan":
        return np.where(base > 2.0, np.float32(np.nan), base).astype(np.float32)
    if kind == "signed_zero":
        return np.where(base > 0, np.float32(0.0), np.float32(-0.0)).astype(np.float32)
    if kind == "spread_tie":                 # one block of every group at the same best score
        out = np.full(n, np.float32(-1.0))
        out[::8] = 1.0
        return out
    if kind == "clustered":                  # the best blocks packed into a few groups
        out = base - 10
        out[rng.integers(0, n, 64) // 8 * 8 + np.arange(64) % 8] += 20
        return out
    raise ValueError(kind)


KINDS = ["normal", "tied", "coarse", "flat", "neg_inf", "nan", "signed_zero", "spread_tie", "clustered"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("complete", [TOP + 1, TOP * 8 - 1, TOP * 8 + 3, 10751, 10752, 16387, 32768])
def test_two_stages_list_a_plain_top_k_s_blocks(kind, complete):
    """Rows past the budget on both sides of the threshold and of TOP groups, every tie and special value pattern:
    the same blocks in block order, ties to lower ids."""

    rng = np.random.default_rng(complete * 31 + KINDS.index(kind))
    scores = _row(kind, complete + 13, rng)                   # blocks past the row's complete ones never count
    got, _ = fused(scores, complete)
    assert got == plain(scores, complete)
    assert len(got) == TOP


@pytest.mark.parametrize("kind, falls_back", [("normal", False), ("clustered", False), ("flat", True),
                                              ("spread_tie", True)])
def test_rows_tied_across_most_groups_fall_back_to_the_tiled_list(kind, falls_back):
    rng = np.random.default_rng(7)
    complete = 32768
    scores = _row(kind, complete, rng)
    got, fell = fused(scores, complete)
    assert fell is falls_back and got == plain(scores, complete)


def test_a_small_candidate_cap_still_lists_the_plain_blocks():
    """With room for TOP groups only, ties at the group cut overflow it, and the fallback lists the same blocks."""

    rng = np.random.default_rng(11)
    for kind in ("tied", "coarse", "normal"):
        scores = _row(kind, 12000, rng)
        got, _ = fused(scores, 12000, cap=TOP)
        assert got == plain(scores, 12000), kind


@pytest.mark.parametrize("seed", range(40))
def test_random_small_rows_with_a_small_top_and_group(seed):
    """Small TOP and GROUP shrink the space so ties, partial last groups and fewer groups than TOP all recur."""

    rng = np.random.default_rng(seed)
    top, group = int(rng.integers(1, 9)), int(rng.choice([2, 4, 8]))
    complete = int(rng.integers(top + 1, 200))
    scores = rng.integers(-3, 4, complete + 5).astype(np.float32)
    scores[rng.random(complete + 5) < 0.1] = -np.inf
    scores[rng.random(complete + 5) < 0.05] = np.nan
    got, _ = fused(scores, complete, top=top, cap=int(rng.integers(1, 40)), group=group)
    assert got == plain(scores, complete, top)


def test_the_group_maximum_is_an_upper_bound_of_every_member_s_key():
    rng = np.random.default_rng(3)
    scores = _row("nan", 1003, rng)
    gm = group_maxima(scores, 1000)
    k = keys(scores[:1000])
    for b in range(1000):
        assert gm[b // qsa.GROUP] >= k[b]
    assert len(gm) == 125


# ---- dispatch -------------------------------------------------------------------------------------------------------

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from tensorfold.families.qwen4_exp.cuda import attention as att  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import attn_multi  # noqa: E402


class _Launch:
    def __init__(self, calls: list, name: str) -> None:
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((self.name, grid, kw))


@pytest.fixture
def calls(monkeypatch):
    seen: list = []
    for name in ("_scores", "_select", "_select_tiles", "_select_fused"):
        monkeypatch.setattr(att, name, _Launch(seen, name))
    monkeypatch.setattr(qsa, "scores", lambda *args: seen.append(("qsa_scores", args[4:], {})))
    monkeypatch.setattr(qsa, "scores_groups", lambda *args: seen.append(("qsa_scores_groups", args[5:], {})))
    monkeypatch.setattr(qsa, "FUSED_FROM", qsa.FUSED_BLOCKS)
    return seen


def _scratch(rows: int, capacity: int, fast: bool) -> att.AttnScratch:
    return att.AttnScratch(rows, 4, 64, capacity, "cpu", budget=2048, ratio=4, fast=fast)


@pytest.mark.parametrize("context, fast, want", [
    (32764, True, ["qsa_scores", "_select"]),
    (43004, True, ["qsa_scores", "_select_tiles"]),            # 10,751 blocks: under the threshold
    (43005, True, ["qsa_scores_groups", "_select_fused"]),     # 10,752 blocks
    (131076, True, ["qsa_scores_groups", "_select_fused"]),
    (262144, True, ["qsa_scores_groups", "_select_fused"]),
    (131076, False, ["_scores", "_select_tiles"]),             # a decode scratch never fuses
])
def test_rows_score_with_group_maxima_and_select_fused_from_the_threshold(calls, context, fast, want):
    sc = _scratch(256, 262144, fast)
    assert (sc.groups is not None) is fast
    iq = torch.zeros((256, 4, 128), dtype=torch.bfloat16)
    pooled = torch.zeros((sc.nb, 128), dtype=torch.bfloat16)
    pos = torch.zeros((1,), dtype=torch.int32)
    att.qsa_rows(iq, pooled, pos, sc, 256, context=context)
    assert [c[0] for c in calls] == want
    blocks = -(-context // 4)
    if want[1] == "_select_fused":
        assert calls[0][1] == (256, blocks, 4, 512)
        kw = calls[1][2]
        assert kw["GBLOCK"] == att.triton.next_power_of_2(-(-blocks // 8)) and kw["CAPG"] == qsa.CAP_GROUPS
        assert kw["TOP"] == 512 and kw["GROUP"] == 8 and kw["TB"] == 4096


def test_only_prompt_scratches_long_enough_hold_group_maxima(monkeypatch):
    monkeypatch.setattr(qsa, "FUSED_FROM", qsa.FUSED_BLOCKS)
    assert _scratch(256, 262144, True).groups.shape == (256, 8192)
    assert _scratch(256, 262144, False).groups is None
    assert _scratch(256, 43004, True).groups is None             # 10,751 blocks: never reaches the threshold
    monkeypatch.setattr(qsa, "FUSED_FROM", 0)
    assert _scratch(256, 262144, True).groups is None


def test_a_window_s_row_view_keeps_the_group_rows(monkeypatch):
    monkeypatch.setattr(qsa, "FUSED_FROM", qsa.FUSED_BLOCKS)
    sc = _scratch(16, 262144, True)
    view = attn_multi._rows_from(sc, 3)
    assert view.groups.data_ptr() == sc.groups[3:].data_ptr() and view.groups.stride(0) == sc.groups.stride(0)
    assert attn_multi._rows_from(_scratch(16, 262144, False), 3).groups is None


def test_the_row_list_words_hold_the_candidate_groups():
    assert _scratch(8, 262144, True).idw >= qsa.CAP_GROUPS


def test_the_startup_geometry_counts_the_group_maxima_only_when_on(monkeypatch):
    from tensorfold.cuda.geometry import PREFILL_ATT_ROWS, gdn_geometry, indexed_stream_geometry
    from tests.test_flashnext_prompt_pieces import FP4_LOCAL
    from tests.test_cuda_capacity import small_config

    t = {**small_config(), **FP4_LOCAL, "layer_types": ["linear_attention", "full_attention"] * 2}
    cap = 262144
    blocks = cap // 4
    sizes = {}
    for on in (0, qsa.FUSED_BLOCKS):
        monkeypatch.setattr(qsa, "FUSED_FROM", on)
        sizes[on] = (gdn_geometry(t, 1, 8, indexed=True).bytes_at(cap),
                     indexed_stream_geometry(t, 4, 8, 2, mtp=True).bytes_at(cap))
    extra = PREFILL_ATT_ROWS * (blocks // 8) * 4
    assert [b - a for a, b in zip(sizes[0], sizes[qsa.FUSED_BLOCKS])] == [extra, extra]
