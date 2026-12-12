"""The fused QSA select (TENSORFOLD_QSA_FUSED_TOPK) against the unfused kernels, byte for byte: qsa_scores.cu writes
the same score words with or without its group maxima, the maxima are the rows' largest keys over each 8 blocks,
``_select_fused`` lists the unfused select's blocks on every tie and special-value pattern, attention reads the same
keys, and a prompt past the threshold prefills and decodes to the same bits.

``qsa.FUSED_FROM`` is patched per test (1 block where a short row must take the fused kernels), so the 8k case runs
the fused path too. The shapes are the shipped indexer's (4 heads of 128 dims, 4-key blocks, a 2,048-key budget)."""

import pytest
import torch
import triton

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from test_flashnext_forward import V, _model  # noqa: E402
from test_flashnext_prompt_cache import _assert_same_state  # noqa: E402
from test_qsa_scores import _inputs  # noqa: E402

from tensorfold.families.qwen4_exp.cuda import attention as att  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import qsa  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.decode import Engine, prefill, serial_decode  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.state import ATT_ROWS  # noqa: E402

DEV = "cuda"
CAP, RATIO, BUDGET = 262151, 4, 2048
TOP = BUDGET // RATIO
ENDS = [8_192, 48_000 + 3, 131_072 + 7, CAP]          # 8k (fused only with the threshold at 1), 48k, 131k, 262k keys
SENTINEL = 0xA7
H, HK, D = 16, 2, 256                                  # Qwen4-35B-A3B's attention heads


def _scratch(rows: int, fused: bool, monkeypatch) -> att.AttnScratch:
    monkeypatch.setattr(qsa, "FUSED_FROM", 1 if fused else 0)
    sc = att.AttnScratch(rows, H, D, CAP, DEV, budget=BUDGET, ratio=RATIO, fast=True)
    assert (sc.groups is not None) is fused
    for t in (sc.scores, sc.ids, sc.nk, sc.sparse):
        t.view(torch.uint8).fill_(SENTINEL)
    return sc


def _keys(scores: torch.Tensor) -> torch.Tensor:
    bits = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 2 ** 31, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def _bytes(sc) -> list[torch.Tensor]:
    return [t.view(torch.uint8).clone() for t in (sc.scores, sc.ids, sc.nk, sc.sparse)]


@pytest.mark.parametrize("kind", ["normal", "ties", "special"])
@pytest.mark.parametrize("end", ENDS)
@pytest.mark.parametrize("rows", [ATT_ROWS, 33, 1])
def test_scores_lists_and_group_maxima_match_the_unfused_kernels(monkeypatch, kind, end, rows):
    nb = -(-CAP // RATIO)
    pooled, iq_all = _inputs(kind, nb, rows + 16, seed=end + rows)
    iq = iq_all[16:16 + rows]
    pos = torch.tensor([end - rows], dtype=torch.int32, device=DEV)
    out = []
    for fused in (False, True):
        sc = _scratch(rows, fused, monkeypatch)
        att.qsa_rows(iq, pooled, pos, sc, rows, context=end)
        torch.cuda.synchronize()
        out.append((_bytes(sc), sc))
    (plain, _), (got, sc) = out
    for name, a, b in zip(("scores", "ids", "nk", "sparse"), plain, got):
        assert torch.equal(a, b), (name, kind, end, rows)
    keys = _keys(sc.scores)
    for r in (0, rows - 1):
        complete = (end - rows + r + 1) // RATIO
        if complete <= TOP:
            continue
        ng = -(-complete // 8)
        padded = torch.zeros(ng * 8, dtype=torch.int64, device=DEV)
        padded[:complete] = keys[r, :complete]
        want = padded.view(ng, 8).amax(dim=1)
        assert torch.equal(sc.groups[r, :ng].to(torch.int64) & 0xFFFFFFFF, want), (kind, end, r)


@pytest.mark.parametrize("end", ENDS)
@pytest.mark.parametrize("pattern", ["normal", "tied", "flat", "neg_inf", "nan", "spread_tie", "clustered"])
def test_the_fused_select_lists_the_unfused_blocks(monkeypatch, end, pattern):
    """Scores written straight into the scratch (no scorer): tied, all-equal (the fallback to the tiled list),
    -inf-masked, NaN, one tie a group across every group (the fallback again) and a few winning groups."""

    rows = ATT_ROWS
    blocks = -(-end // RATIO)
    g = torch.Generator(device=DEV).manual_seed(end)
    base = torch.randn((rows, -(-CAP // RATIO)), generator=g, device=DEV)
    if pattern == "tied":
        scores = torch.floor(base * 2) / 2
    elif pattern == "flat":
        scores = torch.zeros_like(base)
    elif pattern == "neg_inf":
        scores = torch.where(base > 1.5, base, torch.full_like(base, float("-inf")))
    elif pattern == "nan":
        scores = torch.where(base > 2.0, torch.full_like(base, float("nan")), base)
    elif pattern == "spread_tie":
        scores = torch.full_like(base, -1.0)
        scores[:, ::8] = 1.0
    elif pattern == "clustered":
        scores = base - 10
        scores[:, 4096:4096 + 64] += 20
    else:
        scores = base
    pos = torch.tensor([end - rows], dtype=torch.int32, device=DEV)
    lists = []
    for fused in (False, True):
        sc = _scratch(rows, fused, monkeypatch)
        sc.scores.copy_(scores)
        if fused:                                      # the group maxima qsa_scores.cu would leave
            keys = _keys(scores)
            ng = -(-blocks // 8)
            padded = torch.zeros((rows, ng * 8), dtype=torch.int64, device=DEV)
            for r in range(rows):
                complete = min(blocks, (end - rows + r + 1) // RATIO)
                padded[r, :complete] = keys[r, :complete]
            gm = padded.view(rows, ng, 8).amax(dim=2)
            sc.groups[:, :ng] = torch.where(gm >= 2 ** 31, gm - 2 ** 32, gm).to(torch.int32)
        att._launch_select(sc, pos, rows, blocks)
        torch.cuda.synchronize()
        lists.append(_bytes(sc)[1:])
    for a, b in zip(*lists):
        assert torch.equal(a, b), (pattern, end)


@pytest.mark.parametrize("end", ENDS)
def test_attention_reads_the_same_keys_and_writes_the_same_output(monkeypatch, end):
    """Scores, select and the chunked sparse attention with its merge over random bf16 caches: equal outputs."""

    rows, nb = ATT_ROWS, -(-CAP // RATIO)
    pooled, iq = _inputs("ties", nb, rows, seed=end)
    g = torch.Generator(device=DEV).manual_seed(end + 1)
    q = torch.randn((rows, H, D), generator=g, device=DEV).to(torch.bfloat16)
    kc = torch.randn((end, HK, D), generator=g, device=DEV).to(torch.bfloat16)
    vc = torch.randn((end, HK, D), generator=g, device=DEV).to(torch.bfloat16)
    pos = torch.tensor([end - rows], dtype=torch.int32, device=DEV)
    outs = []
    for fused in (False, True):
        sc = _scratch(rows, fused, monkeypatch)
        att.qsa_rows(iq, pooled, pos, sc, rows, context=end)
        outs.append(att.attention(q, kc, vc, pos, sc, rows, D ** -0.5, context=end).clone())
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)), end


def _prompt(n: int, seed: int) -> list[int]:
    return torch.randint(1, V, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.fixture(scope="module")
def w():
    return _model()


def test_a_49k_prompt_prefills_and_decodes_the_same_fused(w, monkeypatch):
    """49,000 tokens (12,250 blocks at the end: past the default threshold) and 24 greedy tokens: the same first
    token, state bits and replies with the fused select at its default threshold and without it."""

    prompt = _prompt(49_000, seed=49)
    runs = {}
    for on in (0, qsa.FUSED_BLOCKS):
        monkeypatch.setattr(qsa, "FUSED_FROM", on)
        e = Engine(w, capacity=50_176, max_rows=8, prefill_rows=2048)
        assert (e.pbuf.attn.groups is not None) is bool(on) and e.buf.attn.groups is None
        first = prefill(e, prompt, None)
        runs[on] = (e, first, serial_decode(e, first, 24, None, stop_eos=False).tokens)
    (a, fa, ta), (b, fb, tb) = runs.values()
    assert fa == fb and ta == tb
    _assert_same_state(a.st, b.st)


def test_the_fused_kernels_compile_for_every_group_width(monkeypatch):
    """GBLOCK takes the next power of two of the launch's groups: each width a 262k window reaches compiles."""

    rows = 8
    for end in (43_008, 65_536, 131_072, CAP):
        blocks = -(-end // RATIO)
        sc = _scratch(rows, True, monkeypatch)
        sc.scores.normal_()
        sc.groups.fill_(-1)                            # every group a candidate: the tiled fallback
        pos = torch.tensor([end - rows], dtype=torch.int32, device=DEV)
        att._launch_select(sc, pos, rows, blocks)
        assert triton.next_power_of_2(qsa.groups(blocks)) <= qsa.MOST_GROUPS
    torch.cuda.synchronize()
