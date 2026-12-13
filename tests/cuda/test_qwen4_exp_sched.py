"""qwen4_exp scheduling on CUDA: replies stay serial decoding's under DFlash2 stream-mean taps, a decode-gap budget
(TENSORFOLD_DECODE_GAP_MS) and a depth table (TENSORFOLD_DRAFT_DEPTHS).

Synthetic: the tiny target with a random drafter (test_qwen4_dflash2.py), greedy and sampled, graphs on and off.

Flash Next EXL3 3.05 bpw under $MODELS with incoai's drafter (``QWEN38_DFLASH2``, default
$MODELS/Qwen3.8-Flash-Next-DFlash2-incoai): drafted replies equal serial ones on code, prose and json for both tap
modes at depths 3 and 7, and MTP at 3 and 6; streams with the drafter equal each alone; a stream filling beside live
ones under a gap budget and a depth table equals each alone. ``QWEN4_C1`` and ``QWEN4_DFLASH2`` add RadixArk's Qwen4
pair, both tap modes. ``SCHED_REPORT`` names a JSON file for acceptance per draft position and the in-process
decode times. Needs about 60 GiB free."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
if torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("Flash Next CUDA kernels run on sm_12x (GB10, RTX 50, RTX PRO 6000) only", allow_module_level=True)

from test_flashnext_forward import V, _model
from test_qwen4_dflash2 import PROMPT, write_drafter

from tensorfold.cuda.streams import Stream
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.qwen4_exp.cuda import dflash2
from tensorfold.families.qwen4_exp.cuda.decode import Engine, mtp_decode, prefill, serial_decode
from tensorfold.families.qwen4_exp.cuda.dflash2 import Drafter
from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder
from tensorfold.families.qwen4_exp.cuda.prompt_plan import LIVE_ROWS

SAMPLINGS = [None, Sampling(seed=1234, top_k=20, top_p=0.95)]
MODELS = Path(os.environ.get("MODELS", "/home/agis/models"))
FN_PACK = MODELS / "Qwen3.8-Flash-Next-exl3-3.05bpw"
FN_DRAFTER = Path(os.environ.get("QWEN38_DFLASH2", MODELS / "Qwen3.8-Flash-Next-DFlash2-incoai"))
TASKS = {"code": "Write a Python function that merges overlapping intervals, with type hints and a docstring.",
         "prose": "Explain in three paragraphs why the sky is blue.",
         "json": 'Return a JSON object listing five European capitals as {"cities": [{"name", "country"}]}.'}
REPORT: dict = {}


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _tokens(seed: int, n: int, top: int) -> list[int]:
    return torch.randint(10, top, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def _alone(w, prompt, sampling, count, kv="bf16", capacity=4096):
    e = Engine(w, capacity=capacity, max_rows=8, prefill_rows=512, kv_dtype=kv)
    out = serial_decode(e, prefill(e, prompt, sampling), count, sampling, stop_eos=False).tokens
    del e
    return out


def _per_position(res, depth: int) -> list[list[int]]:
    """[kept, drafted] per draft position over a decode's rounds."""

    drafted, kept = [0] * depth, [0] * depth
    for width, keep in zip(res.widths, res.keeps):
        for k in range(min(width - 1, depth)):
            drafted[k] += 1
            kept[k] += k < keep - 1
    return [[a, n] for a, n in zip(kept, drafted)]


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    out = os.environ.get("SCHED_REPORT")
    if out and REPORT:
        Path(out).write_text(json.dumps(REPORT, indent=1))


# -- synthetic ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def drafter_dir(tmp_path_factory):
    return write_drafter(tmp_path_factory.mktemp("dflash2"))


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_mean_taps_draft_serial_replies(drafter_dir, monkeypatch, sampling, graphs):
    monkeypatch.setenv(dflash2.TAPS_ENV, "mean")
    w = _model()
    ref_e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64)
    first = prefill(ref_e, PROMPT, sampling)
    ref = serial_decode(ref_e, first, 40, sampling).tokens
    d = Drafter(drafter_dir, w, capacity=1024)
    assert d.mean_taps
    d.warm(graphs)
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64, graphs=graphs, taps=d.tapped, tap_mean=True)
    assert prefill(e, PROMPT, sampling, drafter=d) == first
    got = mtp_decode(e, first, 40, sampling, drafter=d)
    assert got.tokens == ref
    assert got.drafters["dflash2"][0] > 0


class Spied(MultiDecoder):
    """Records the rows of every prompt pass planned while a stream decodes."""

    beside: list | None = None

    def _pieces(self, rows=None):
        got = super()._pieces(rows)
        if self.beside is not None and got and any(not s.done for s in self.streams.values()):
            self.beside.append(sum(n for _, _, n in got))
        return got


def _staggered(dec: Spied, prompts, samplings, counts, *, rounds_between=3):
    """Admit the first stream, run a few rounds, then each next one while the others decode; returns each reply, the
    streams and the rows of every pass that ran beside a live stream."""

    dec.beside = beside = []
    outs, streams = [], []
    for prompt, sampling, count in zip(prompts, samplings, counts):
        got: list[int] = []
        s = Stream(list(prompt), count, sampling, stop_eos=False, emit=lambda new, got=got: got.extend(new))
        dec.admit(s)
        outs.append(got)
        streams.append(s)
        for _ in range(rounds_between):
            if dec.live():
                dec.finish(dec.round())
    while dec.live():
        dec.finish(dec.round())
    return outs, streams, beside


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_a_gap_budget_and_a_depth_table_keep_each_reply(sampling, graphs):
    w = _model()
    prompts = [_tokens(1, 40, V), _tokens(2, 1500, V), _tokens(3, 900, V), _tokens(4, 30, V)]
    samplings = [sampling, None, Sampling(seed=7, top_k=20, top_p=0.95), sampling]
    counts = [60, 30, 30, 20]
    refs = [_alone(w, p, s, n) for p, s, n in zip(prompts, samplings, counts)]
    dec = Spied(w, slots=4, capacity=4096, depth=6, confidence=0.3, stop_eos=False, prefill_rows=2048,
                graphs=graphs, depths=((1, 6), (2, 3), (3, 2)), gap_s=0.001, count_drafters=True)
    if graphs:
        dec.warm()
    outs, streams, beside = _staggered(dec, prompts, samplings, counts)
    assert outs == refs
    # a converged pass is first timed inside a round: from then on the budget holds live passes to PASS_MIN
    assert 512 in beside and all(n <= 512 for n in beside[1:]), beside
    assert any(s.drafted for s in streams)


# -- Flash Next EXL3 with incoai's drafter ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def flash_next():
    if not (FN_PACK / "config.json").exists():
        pytest.skip("the Flash Next EXL3 pack is not here")
    from tensorfold.families.qwen4_exp.cuda import exl3_mm
    from tensorfold.families.qwen4_exp.cuda.weights import load

    exl3_mm.use(exl3_mm.Switches())                               # served: the 4,096-row routed window
    w = load(FN_PACK, mtp=True, draft_vocab="default")
    yield w
    del w
    _free()


def _chat(root: Path, text: str) -> list[int]:
    """A user turn as the server renders it, thinking off (tools/prefill_cold.py's way, without transformers)."""

    from tokenizers import Tokenizer

    from tensorfold.cuda.chat_template import ChatTemplate
    from tensorfold.families.qwen4_exp import text_dir

    folder = text_dir(root)
    rendered = ChatTemplate(folder).render([{"role": "user", "content": text}], tools=None, enable_thinking=False)
    return Tokenizer.from_file(str(folder / "tokenizer.json")).encode(rendered, add_special_tokens=False).ids


def _pair(w, root: Path, drafter_dir: Path, monkeypatch, label: str, arms, tokens: int = 256) -> None:
    """Every arm's drafted reply equals the serial one on code, prose and json; acceptance per position in REPORT."""

    prompts = {k: _chat(root, t) for k, t in TASKS.items()}
    e = Engine(w, capacity=8192, max_rows=8, prefill_rows=1024, graphs=True)
    refs = {}
    for kind, prompt in prompts.items():
        first = prefill(e, prompt, None)
        refs[kind] = (first, serial_decode(e, first, tokens, None))
    del e
    _free()
    report = REPORT.setdefault(label, {"serial_s": {k: round(r.seconds, 3) for k, (_, r) in refs.items()}})
    for name, mode, depth in arms:
        d = None
        if mode is not None:
            monkeypatch.setenv(dflash2.TAPS_ENV, mode)
            monkeypatch.setenv(dflash2.DEPTH_ENV, str(depth))
            d = Drafter(drafter_dir, w, capacity=8192)
            d.warm(True)
        e = Engine(w, capacity=8192, max_rows=8, prefill_rows=1024, graphs=True,
                   graph_rows=max(8, depth + 1), taps=d.tapped if d else (), tap_mean=bool(d and d.mean_taps))
        arm = report.setdefault(name, {})
        for kind, prompt in prompts.items():
            first, ref = refs[kind]
            assert prefill(e, prompt, None, drafter=d) == first
            got = mtp_decode(e, first, tokens, None, depth=depth, drafter=d)
            assert got.tokens == ref.tokens, (name, kind)
            arm[kind] = {"tokens": len(got.tokens), "rounds": got.rounds, "drafted": got.drafted,
                         "accepted": got.accepted, "per_position": _per_position(got, depth),
                         "tokens_per_round": round(len(got.committed) / max(got.rounds, 1), 2),
                         "decode_s": round(got.seconds, 3)}
        del e, d
        _free()
    print(json.dumps({label: report}))


def test_flash_next_dflash2_drafts_serial_tokens_on_exl3(flash_next, monkeypatch):
    if not (FN_DRAFTER / "config.json").exists():
        pytest.skip(f"no Flash Next drafter at {FN_DRAFTER}")
    arms = [("mtp-d3", None, 3), ("mtp-d6", None, 6), ("dflash2-mean-d3", "mean", 3), ("dflash2-mix-d3", "mix", 3),
            ("dflash2-mean-d7", "mean", 7)]
    _pair(flash_next, FN_PACK, FN_DRAFTER, monkeypatch, "flash_next", arms)
    got = REPORT["flash_next"]
    assert all(got["dflash2-mean-d3"][k]["accepted"] > 0 for k in TASKS)


@pytest.mark.parametrize("graphs", [False, True])
def test_flash_next_streams_with_dflash2_equal_each_alone_on_exl3(flash_next, monkeypatch, graphs):
    if not (FN_DRAFTER / "config.json").exists():
        pytest.skip(f"no Flash Next drafter at {FN_DRAFTER}")
    monkeypatch.setenv(dflash2.TAPS_ENV, "mean")
    monkeypatch.setenv(dflash2.DEPTH_ENV, "3")
    w = flash_next
    prompts = [_tokens(21, 700, 150_000), _tokens(22, 90, 150_000), _tokens(23, 1300, 150_000)]
    samplings = [None, Sampling(1234, 1.0, 20, 0.95), None]
    counts = [64, 16, 32]                                # they end apart: the last runs alone and drafts DFlash2
    refs = [_alone(w, p, s, n, kv="int8") for p, s, n in zip(prompts, samplings, counts)]
    d = Drafter(FN_DRAFTER, w, capacity=4096)
    d.warm(graphs)
    dec = MultiDecoder(w, slots=3, capacity=4096, depth=6, kv_dtype="int8", stop_eos=False, graphs=graphs,
                       drafter=d, count_drafters=True)
    if graphs:
        dec.warm()
    outs, streams = [], []
    for prompt, sampling, count in zip(prompts, samplings, counts):
        got: list[int] = []
        s = Stream(list(prompt), count, sampling, stop_eos=False, emit=lambda new, got=got: got.extend(new))
        dec.admit(s)
        outs.append(got)
        streams.append(s)
    while dec.live():
        dec.finish(dec.round())
    assert outs == refs
    assert streams[0].drafters.get("dflash2", [0])[0] > 0
    del dec, d
    _free()


def test_flash_next_gap_budget_and_depth_table_keep_replies_on_exl3(flash_next):
    """A 6,000-token prompt fills beside two live streams under a 0.2 s budget and a 6/3/2 table, as served (int8 KV,
    graphs): every reply equals its own alone, and the budget narrowed the live passes below LIVE_ROWS."""

    w = flash_next
    prompts = [_tokens(31, 200, 150_000), _tokens(32, 6000, 150_000), _tokens(33, 300, 150_000)]
    samplings = [None, Sampling(7, 1.0, 20, 0.95), None]
    counts = [96, 24, 48]
    refs = [_alone(w, p, s, n, kv="int8", capacity=8192) for p, s, n in zip(prompts, samplings, counts)]
    dec = Spied(w, slots=3, capacity=8192, depth=6, kv_dtype="int8", stop_eos=False, graphs=True,
                prefill_rows=4096, depths=((1, 6), (2, 3), (3, 2)), gap_s=0.2, count_drafters=True)
    dec.warm()
    outs, _, beside = _staggered(dec, [prompts[0], prompts[2], prompts[1]], [samplings[0], samplings[2], samplings[1]],
                                 [counts[0], counts[2], counts[1]], rounds_between=4)
    assert outs == [refs[0], refs[2], refs[1]]
    REPORT["flash_next_gap"] = {"live_pass_rows": beside, "round_s": dec.round_s, "row_s": dec.row_s}
    assert beside and max(beside) < LIVE_ROWS            # without the budget: 3,072 and 2,928
    del dec
    _free()


# -- Qwen4 with RadixArk's drafter: which tap mode it was trained on -----------------------------------------------
def test_qwen4_radixark_drafter_tap_modes(monkeypatch):
    root, drafter = os.environ.get("QWEN4_C1"), os.environ.get("QWEN4_DFLASH2")
    if not root or not drafter:
        pytest.skip("QWEN4_C1 and QWEN4_DFLASH2: the target checkpoint and the drafter's folders")
    from tensorfold.families.qwen4_exp.cuda.weights import load

    w = load(root, mtp=True, draft_vocab="default")
    _pair(w, Path(root), Path(drafter), monkeypatch, "qwen4",
          [("mtp-d6", None, 6), ("dflash2-mix-d7", "mix", 7), ("dflash2-mean-d7", "mean", 7)], tokens=192)
    del w
    _free()
