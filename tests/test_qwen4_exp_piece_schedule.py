"""TENSORFOLD_PIECE_SCHEDULE: idle prompt pieces by the rows left, up to 16,384 rows, on NVFP4 and EXL3 alike."""

from types import SimpleNamespace

import pytest

from tensorfold.families.qwen4_exp.cuda.prompt_plan import (
    even_tails,
    long_pieces,
    parse_schedule,
    piece_rows,
    piece_schedule,
    pieces_of,
    schedule_text,
    scheduled,
    warm_widths,
)

FLUX = "16384@32768,8192@16384,4096"


@pytest.mark.parametrize("value,pairs", [
    (FLUX, ((16384, 32768), (8192, 16384), (4096, 0))),
    ("8192", ((8192, 0),)),
    (" 16384@16384 , 2048 ", ((16384, 16384), (2048, 0))),
    ("256", ((256, 0),)),
])
def test_a_schedule_parses_to_width_and_threshold_pairs(value, pairs, monkeypatch):
    monkeypatch.setenv("TENSORFOLD_PIECE_SCHEDULE", value)
    assert piece_schedule() == pairs


@pytest.mark.parametrize("value", ["", "   "])
def test_unset_or_empty_is_no_schedule(value, monkeypatch):
    monkeypatch.setenv("TENSORFOLD_PIECE_SCHEDULE", value)
    assert piece_schedule() == ()
    monkeypatch.delenv("TENSORFOLD_PIECE_SCHEDULE")
    assert piece_schedule() == ()


@pytest.mark.parametrize("value", [
    "16384@32768",            # no bare width to end on
    "16384,8192",             # a bare width before the end
    "32768@65536,4096",       # past 16,384 rows
    "128",                    # under 256 rows
    "4096@8192,8192",         # widths must fall
    "8192@8192,4096@16384,2048",   # thresholds must fall
    "8192@x,4096",
    "8k",
    "8192@,4096",
    "-4096",
])
def test_a_malformed_schedule_stops_the_start(value, monkeypatch):
    monkeypatch.setenv("TENSORFOLD_PIECE_SCHEDULE", value)
    with pytest.raises(ValueError, match="TENSORFOLD_PIECE_SCHEDULE"):
        piece_schedule()


def test_pieces_follow_the_schedule_by_the_rows_left():
    with scheduled(parse_schedule(FLUX)):
        got = [piece_rows(16384, left) for left in (262144, 32768, 32767, 16384, 16383, 100)]
        assert got == [16384, 16384, 8192, 8192, 4096, 4096]
        assert piece_rows(8192, 262144) == 8192            # never past the buffers' rows
        assert warm_widths(16384) == [16384, 8192, 4096]
        assert warm_widths(8192) == [8192, 4096]
    assert piece_rows(16384, 100) == 16384                 # nothing installed: the buffers' rows


def test_a_schedule_takes_precedence_over_the_long_piece_threshold():
    with long_pieces(8192), scheduled(parse_schedule("8192@16384,4096")):
        assert [piece_rows(8192, left) for left in (20000, 10000, 100)] == [8192, 4096, 4096]
        assert warm_widths(8192) == [8192, 4096]


def test_a_warm_up_width_overrides_the_schedule_and_the_even_tail():
    with scheduled(parse_schedule(FLUX)), even_tails(True):
        with pieces_of(4096, 16384):
            assert piece_rows(16384, 262144) == 4096 and piece_rows(16384, 4096 + 19) == 4096
        with pieces_of(16384, 16384):
            assert piece_rows(16384, 100) == 16384
        assert piece_rows(16384, 262144) == 16384


def test_the_even_tail_applies_to_the_scheduled_width():
    with scheduled(parse_schedule("8192@16384,4096")), even_tails(True):
        assert piece_rows(8192, 4096 + 100) == 2096         # the last two pieces split 4,196 rows evenly
        assert piece_rows(8192, 20000) == 8192


def test_the_boot_line_names_every_width():
    assert schedule_text(parse_schedule(FLUX)) == ("16384 rows while 32768+ prompt rows remain, 8192 rows while "
                                                   "16384+ prompt rows remain, else 4096")
    assert schedule_text(parse_schedule("8192")) == "8192 rows"


@pytest.mark.torch
@pytest.mark.parametrize("schedule,widths", [
    ("16384", [16384, 16384, 7232]),
    (FLUX, [16384, 8192, 4096, 4096, 4096, 3136]),        # 23,616 rows left after the 16K piece, 15,424 after 8K
    ("8192@20000,2048", [8192] * 3 + [2048] * 7 + [1088]),
])
def test_the_serial_plan_follows_the_schedule(schedule, widths):
    pytest.importorskip("triton")
    from tensorfold.families.qwen4_exp.cuda.decode import chunk_plan

    with scheduled(parse_schedule(schedule)):
        assert [end - start for start, end, _ in chunk_plan(0, 40000, 16384, [])] == widths
        plan = chunk_plan(0, 40000, 16384, [10000])
    # the chunk's DeltaNet chain leaves the kept state as it passes, so one point inside does not cut it
    assert [end - start for start, end, _ in plan] == widths and [p for *_, here in plan for p in here] == [10000]


@pytest.mark.torch
def test_an_idle_pass_packs_concurrent_prompts_up_to_the_scheduled_width():
    pytest.importorskip("triton")
    from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder

    dec = object.__new__(MultiDecoder)
    dec.prefill_rows, dec.share, dec.round_s, dec.row_s = 16384, 0.0, None, None
    dec.streams, dec.passed, dec.slots = {}, {}, [None] * 8
    prompts = [SimpleNamespace(sid=i, prompt=[1] * 2000, background=False) for i in range(8)]
    dec.filling = list(prompts)
    dec.fills = {p.sid: [SimpleNamespace(stops=[]), False, 0, None] for p in prompts}
    with scheduled(parse_schedule("16384")):
        assert dec._pieces() == [(p, 0, 2000) for p in prompts]          # 16,000 rows: one 16K-buffer pass
    with scheduled(parse_schedule(FLUX)):                                # under 16,384 rows left: 4,096-row pieces
        assert dec._pieces() == [(prompts[0], 0, 2000), (prompts[1], 0, 2000), (prompts[2], 0, 96)]
    with scheduled(parse_schedule("4096")):
        assert dec._pieces() == [(prompts[0], 0, 2000), (prompts[1], 0, 2000), (prompts[2], 0, 96)]


@pytest.mark.torch
def test_the_schedule_and_prefill_rows_must_agree(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine

    monkeypatch.setenv("TENSORFOLD_PIECE_SCHEDULE", "16384@32768,4096")
    monkeypatch.setenv("TENSORFOLD_PREFILL_ROWS", "8192")
    with pytest.raises(ValueError, match="disagree"):
        FlashNextEngine(tmp_path)
