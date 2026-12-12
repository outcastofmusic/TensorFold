"""qwen4_exp scheduling on CPU: incoai's Flash Next DFlash2 drafter binds with stream-mean taps, prompt passes beside
live streams sized to a decode-gap budget (TENSORFOLD_DECODE_GAP_MS) and MTP depth by live streams
(TENSORFOLD_DRAFT_DEPTHS)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_cuda_geometry import allocations  # noqa: F401  (fixture: fake triton, so multi imports)

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")

from tensorfold.families.qwen4_exp.cuda import dflash2, draft_depths, prompt_plan
from tensorfold.families.qwen4_exp.cuda.prompt_plan import LIVE_ROWS, pass_limit

FLASH_NEXT = json.loads((Path(__file__).parent / "fixtures" / "qwen4_exp" / "dflash2_flashnext_config.json").read_text())


# -- Flash Next's DFlash2 drafter ----------------------------------------------------------------------------------
def test_incoai_drafter_taps_layers_6_to_46_of_flash_nexts_48():
    assert dflash2.check_config(FLASH_NEXT, layers=48, hidden=2560, vocab=248320) == (6, 16, 26, 36, 46)


def test_incoai_drafter_does_not_bind_to_qwen4():
    with pytest.raises(ValueError, match="hidden size"):
        dflash2.check_config(FLASH_NEXT, layers=40, hidden=2048, vocab=248320)


def test_tap_mode_defaults_to_the_mix_and_refuses_others(monkeypatch):
    monkeypatch.delenv(dflash2.TAPS_ENV, raising=False)
    assert dflash2.tap_mode() == "mix"
    monkeypatch.setenv(dflash2.TAPS_ENV, "mean")
    assert dflash2.tap_mode() == "mean"
    monkeypatch.setenv(dflash2.TAPS_ENV, "avg")
    with pytest.raises(ValueError, match="mix or mean"):
        dflash2.tap_mode()


@pytest.mark.parametrize("mean", [False, True])
def test_a_tap_keeps_the_read_out_or_the_mean_of_the_streams(mean):
    from tensorfold.families.qwen4_exp.cuda.forward import _keep_tap, _tap

    R, streams, hidden = 3, 4, 2
    b = SimpleNamespace(rows=4, ids=torch.zeros(4))
    dflash2.set_taps(b, (5,), hidden, mean=mean)
    b.h = torch.arange(4 * streams * hidden, dtype=torch.float32).reshape(4, streams * hidden).to(torch.bfloat16)
    b.mixed = torch.full((4, hidden), -1.0, dtype=torch.bfloat16)
    _keep_tap(_tap(b, 5), b, R, streams)
    want = b.h[:R].float().view(R, streams, hidden).mean(1) if mean else b.mixed[:R].float()
    assert torch.equal(b.taps[:R].float(), want)
    assert b.taps[0].tolist() == ([3.0, 4.0] if mean else [-1.0, -1.0])       # row 0's streams: 0/1, 2/3, 4/5, 6/7


# -- the decode-gap budget -----------------------------------------------------------------------------------------
def test_gap_budget_reads_milliseconds(monkeypatch):
    monkeypatch.delenv(prompt_plan.GAP_ENV, raising=False)
    assert prompt_plan.decode_gap_s() == 0.0
    for off in ("", "0"):
        monkeypatch.setenv(prompt_plan.GAP_ENV, off)
        assert prompt_plan.decode_gap_s() == 0.0
    monkeypatch.setenv(prompt_plan.GAP_ENV, "1500")
    assert prompt_plan.decode_gap_s() == 1.5
    for bad in ("50", "40000", "1.5", "fast"):
        monkeypatch.setenv(prompt_plan.GAP_ENV, bad)
        with pytest.raises(ValueError, match="milliseconds"):
            prompt_plan.decode_gap_s()


def test_gap_budget_replaces_the_fixed_cap_once_rounds_are_timed():
    assert pass_limit(4096, True, 0.0, None, None, 512, gap_s=1.0) == LIVE_ROWS       # untimed: the fixed cap
    assert pass_limit(4096, True, 0.0, 0.05, 5e-4, 512, gap_s=1.0) == 1856           # 0.95 s of 0.5 ms rows
    assert pass_limit(16384, True, 0.0, 0.05, 5e-5, 512, gap_s=1.0) == 16384         # past LIVE_ROWS, up to the buffers
    assert pass_limit(4096, True, 0.0, 0.05, 5e-5, 512, gap_s=1.0) == 4096
    assert pass_limit(4096, True, 0.0, 2.0, 5e-4, 512, gap_s=1.0) == 512             # rounds already past the gap
    assert pass_limit(4096, False, 0.0, 0.05, 5e-4, 512, gap_s=1.0) == 4096          # nothing live: whole pieces
    assert pass_limit(4096, True, 0.0, 0.05, 5e-4, 512) == LIVE_ROWS                 # off: as before
    assert pass_limit(4096, True, 0.5, 0.05, 5e-4, 512, gap_s=2.0) == 512            # a share narrows it further


def test_the_width_settles_where_a_whole_pass_fits_the_gap(allocations):  # noqa: F811
    """A pass costs a fixed 0.3 s plus 0.2 ms a row; rounds alone take 0.05 s. With a 1 s gap the width moves to where
    a pass and a round take 1 s: (1 - 0.05 - 0.3) / 0.2 ms = 3,250 rows, so 3,200 on the 64-row grid."""

    multi = importlib.import_module("tensorfold.families.qwen4_exp.cuda.multi")
    dec = multi.MultiDecoder.__new__(multi.MultiDecoder)
    dec.streams, dec.filling, dec.fills = {0: SimpleNamespace(done=False)}, [], {}
    dec.prefill_rows, dec.share, dec.round_s, dec.row_s, dec.gap_s = 16384, 0.0, None, None, 1.0
    assert dec._pass_rows() == LIVE_ROWS
    dec._timed(0.05, 0)
    for _ in range(60):
        rows = dec._pass_rows()
        dec._timed(0.05 + 0.3 + rows * 2e-4, rows)               # a converged round: the pass inside the round
    assert 3008 <= dec._pass_rows() <= 3264
    assert 0.05 + 0.3 + dec._pass_rows() * 2e-4 <= 1.0 + 64 * 2e-4


# -- draft depth by live streams -----------------------------------------------------------------------------------
def test_depth_table_parses_and_picks_by_streams(monkeypatch):
    table = draft_depths.parse("1:7, 3:3, 5:2")
    assert table == ((1, 7), (3, 3), (5, 2))
    assert [draft_depths.depth_for(table, n) for n in range(10)] == [7, 7, 7, 3, 3, 2, 2, 2, 2, 2]
    assert draft_depths.most(table) == 7
    assert draft_depths.text(table) == "7 at 1-2, 3 at 3-4, 2 from 5 streams"
    assert draft_depths.text(draft_depths.parse("1:4")) == "4 from 1 streams"
    monkeypatch.delenv(draft_depths.ENV, raising=False)
    assert draft_depths.read() == ()
    monkeypatch.setenv(draft_depths.ENV, "1:6,8:3")
    assert draft_depths.read() == ((1, 6), (8, 3))


@pytest.mark.parametrize(("value", "words"), [
    ("2:7,4:3", "from 1"),
    ("1:7,3:3,3:2", "rising"),
    ("1:7,3", "STREAMS:DEPTH"),
    ("1:7,", "STREAMS:DEPTH"),
    ("1:0", "depths of 1"),
    ("1:16", "depths of 1"),
])
def test_a_malformed_depth_table_stops_the_start(value, words):
    with pytest.raises(ValueError, match=words):
        draft_depths.parse(value)


def test_a_round_drafts_the_tables_depth_for_its_streams(allocations):  # noqa: F811
    multi = importlib.import_module("tensorfold.families.qwen4_exp.cuda.multi")
    dec = multi.MultiDecoder.__new__(multi.MultiDecoder)
    dec.depth, dec.streams = 7, {}
    assert dec._depth_now() == 7                                     # no table: the boot depth
    dec.depths = ((1, 7), (3, 3), (5, 2))
    for n, want in [(1, 7), (2, 7), (3, 3), (4, 3), (5, 2), (8, 2)]:
        dec.streams = {i: SimpleNamespace(done=False) for i in range(n)}
        dec.streams[99] = SimpleNamespace(done=True)                # a finished stream does not count
        assert dec._depth_now() == want, n
