"""TENSORFOLD_PIECE_SCHEDULE's wide pieces commit the bits 2,048-row pieces do: the last row's logits, every cache row
and recurrent state, a greedy reply, and a state kept inside a 16,384-row piece that resumes to a fresh prefill.

The tiny ModelOpt checkpoint (NVFP4 experts, MXFP8 linears) runs wherever a GPU does. With
``TENSORFOLD_EXL3_FLASHNEXT`` naming an EXL3 Flash Next pack, a model cut to two layers runs the EXL3 path the same
way, its scratch sized for 16,384-row pieces as the engine sizes it under the schedule."""

import os
import sys
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA state comparisons require an NVIDIA GPU", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parent))
from nvfp4_tiny import write  # noqa: E402
from test_flashnext_nvfp4_pieces import _assert_same_state, _bits, _last_logits, _prompt, _snap_diff  # noqa: E402

from tensorfold.families.qwen4_exp.cuda.decode import Engine, chunk_plan, prefill, serial_decode  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.prompt_plan import parse_schedule, scheduled  # noqa: E402

LENGTH = 37000             # one 16,384-row piece, an 8,192, then 4,096s and a short last one
SCHEDULE = "16384@32768,8192@16384,4096"
WIDTHS = [16384, 8192, 4096, 4096, 4096, 136]
CUT = 9001                 # a kept point inside the first, 16,384-row piece
REPLY = 32
CAPACITY = 37376
EXL3 = os.environ.get("TENSORFOLD_EXL3_FLASHNEXT", "")


@pytest.fixture(scope="module", params=["nvfp4", "exl3"])
def model(request, tmp_path_factory):
    if request.param == "nvfp4":
        from tensorfold.families.qwen4_exp.cuda.weights import load

        root = write(tmp_path_factory.mktemp("nvfp4-schedule"), layers=4, experts=16, hidden=512, mxfp8=True,
                     ple_nvfp4=True)
        w = load(root, mtp=True)
        yield w
    else:
        if not EXL3 or not Path(EXL3).is_dir():
            pytest.skip("TENSORFOLD_EXL3_FLASHNEXT: an EXL3 Flash Next pack")
        from dataclasses import replace

        from tensorfold.families.qwen4_exp.cuda import exl3, exl3_mm
        from tensorfold.families.qwen4_exp.cuda import weights as W

        real, previous = W.Config.read, exl3_mm.use(replace(exl3_mm.current(), prompt_rows=16384))

        def cut(d):
            c = real(d)
            c.layers = 2
            c.ple_layers = [i for i in c.ple_layers if i < 2]
            return c

        W.Config.read = staticmethod(cut)
        try:
            w = exl3.load(EXL3, "cuda", mtp=True, draft_vocab="default")
        finally:
            W.Config.read = real
        try:
            yield w
        finally:
            exl3_mm.use(previous)
    del w
    torch.cuda.empty_cache()


def test_the_schedule_cuts_the_planned_widths():
    with scheduled(parse_schedule(SCHEDULE)):
        assert [end - start for start, end, _ in chunk_plan(0, LENGTH, 16384, ())] == WIDTHS


@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
def test_scheduled_pieces_give_the_2048_row_fill_its_logits_state_and_greedy_reply(model, kv_dtype):
    narrow = Engine(model, capacity=CAPACITY, max_rows=8, prefill_rows=2048, kv_dtype=kv_dtype, graphs=False)
    wide = Engine(model, capacity=CAPACITY, max_rows=8, prefill_rows=16384, kv_dtype=kv_dtype, graphs=False)
    prompt = _prompt(LENGTH, model.cfg.vocab)
    want = _bits(_last_logits(narrow, prompt))
    with scheduled(parse_schedule(SCHEDULE)):
        assert _bits(_last_logits(wide, prompt)) == want
    _assert_same_state(wide.st, narrow.st)
    first = prefill(narrow, prompt, None)
    reply = serial_decode(narrow, first, REPLY, None, stop_eos=False).tokens
    with scheduled(parse_schedule(SCHEDULE)):
        assert prefill(wide, prompt, None, keep_at=CUT) == first
        assert serial_decode(wide, first, REPLY, None, stop_eos=False).tokens == reply
        kept = wide.kept
        fresh = Engine(model, capacity=CAPACITY, max_rows=8, prefill_rows=2048, kv_dtype=kv_dtype, graphs=False)
        prefill(fresh, prompt[:CUT], None)
        assert _snap_diff(kept["state"], fresh.st.snapshot()) == []
        assert _bits(_last_logits(wide, prompt, resume=kept)) == want


def test_a_single_16384_row_width_matches_too(model):
    narrow = Engine(model, capacity=CAPACITY, max_rows=8, prefill_rows=2048, graphs=False)
    wide = Engine(model, capacity=CAPACITY, max_rows=8, prefill_rows=16384, graphs=False)
    prompt = _prompt(LENGTH, model.cfg.vocab, seed=23)
    with scheduled(parse_schedule("16384")):
        assert _bits(_last_logits(wide, prompt)) == _bits(_last_logits(narrow, prompt))
    _assert_same_state(wide.st, narrow.st)
