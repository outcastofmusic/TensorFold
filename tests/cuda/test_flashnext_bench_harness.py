"""SparkModelBench's two server needs on Flash Next's CUDA engines, over toy weights: a prompt's log probabilities
equal the teacher-forced forward's, on the one-stream and the concurrent engine and beside a live decode, and a
``cache_salt`` misses every state kept under another salt, in memory and on disk."""

import math

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from test_flashnext_forward import _model  # noqa: E402
from test_flashnext_prompt_cache import CHUNK, _engine_shim, _generate, _prompt  # noqa: E402

from tensorfold.cuda import disk_states  # noqa: E402
from tensorfold.cuda.disk_states import DiskStates  # noqa: E402
from tensorfold.cuda.streams import Stream  # noqa: E402
from tensorfold.engine.probabilities import PromptProbabilities  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.decode import (  # noqa: E402
    Engine, chunk_plan, prefill, prefill_begin, prefill_chunk)
from tensorfold.families.qwen4_exp.cuda.forward import SCORE_ROWS, commit, forward  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder  # noqa: E402

N = 300                     # past SCORE_ROWS, so a wide chunk heads its rows in more than one block


@pytest.fixture(scope="module")
def w():
    return _model()


def _teacher(w, prompt) -> torch.Tensor:
    """Each prompt row's logits from one-token decode steps, every earlier token forced: [len - 1, V] fp32."""

    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=CHUNK)
    e.reset()
    rows = []
    for t in prompt[:-1]:
        rows.append(forward(w, e.st, e.buf, [t])[0].float().clone())
        commit(w, e.st, e.buf, 1, 1)
    return torch.stack(rows)


def _prefix_last(w, prompt, p: int, prefill_rows: int) -> torch.Tensor:
    """The prompt path's own head on its last row: the logits a prefill of prompt[:p] samples from."""

    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=prefill_rows)
    head = prompt[:p]
    for start, end, here in chunk_plan(prefill_begin(e, head, mtp=False), p, prefill_rows, set()):
        last, _ = prefill_chunk(e, head, start, mtp=False, points=here, end=end)
    return last[-1].float().clone()


def _values(rows: PromptProbabilities, prompt) -> torch.Tensor:
    return torch.tensor([row["logprob"] for row in rows.prompt_rows(prompt)])


def _bf16_ulps(x: torch.Tensor, n: int = 2) -> float:
    """``n`` bf16 steps at the largest magnitude of ``x``: the logits are bf16, so one rounding apart is one step."""

    return n * 2.0 ** (math.floor(math.log2(float(x.abs().max()))) - 7)


def _check(w, prompt, rows: PromptProbabilities, prefill_rows: int) -> None:
    got = _values(rows, prompt)
    teacher = _teacher(w, prompt).cpu()           # got is built from Python floats on the CPU
    want = torch.log_softmax(teacher, -1)[torch.arange(len(prompt) - 1), torch.tensor(prompt[1:])]
    # prompt chunks and decode steps agree to bf16 rounding (test_prefill_tracks_the_decode_path)
    err = float((got - want).abs().mean())
    assert float((got - want).abs().max()) <= 0.05 * float(teacher.abs().max()), float((got - want).abs().max())
    assert err <= 0.01 * float(teacher.abs().max())
    # and to nothing like a neighbouring row's: an off-by-one is not inside the tolerance
    assert float((got[1:] - want[:-1]).abs().mean()) > 5 * err and float((got[:-1] - want[1:]).abs().mean()) > 5 * err
    # each row is the prompt path's own: what a prefill of the prompt up to it samples from
    for p in sorted({1, 2, CHUNK - 1, CHUNK, CHUNK + 1, SCORE_ROWS, SCORE_ROWS + 1, len(prompt) - 1}):
        last = _prefix_last(w, prompt, p, prefill_rows)
        ref = float(torch.log_softmax(last, -1)[prompt[p]])
        assert abs(float(got[p - 1]) - ref) <= _bf16_ulps(last, 4), (p, float(got[p - 1]), ref)


@pytest.mark.parametrize("prefill_rows", [CHUNK, 256])
def test_a_prefill_scores_every_prompt_row(w, prefill_rows):
    prompt = _prompt(N, seed=11)
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=prefill_rows)
    rows = PromptProbabilities(2, len(prompt), 1)
    first = prefill(e, prompt, None, mtp=False, probabilities=rows)
    _check(w, prompt, rows, prefill_rows)
    assert rows.emitted([first])[0]["id"] == first
    # the head of the last row is untouched by the scoring: the same first token as a plain prefill
    assert first == prefill(Engine(w, capacity=1024, max_rows=8, prefill_rows=prefill_rows), prompt, None, mtp=False)


def test_the_one_stream_engine_scores_a_prompt_through_its_serial_path(w):
    prompt = _prompt(N, seed=12)
    eng = _engine_shim(w)
    _generate(eng, prompt[:100], None)                         # a kept chain the scoring must leave alone
    kept = [ids for ids, _ in eng.cache]
    rows = PromptProbabilities(0, len(prompt), 4)
    out, stats = _generate(eng, prompt, None, max_tokens=4, draft=False, probabilities=rows)
    assert stats["cached"] == 0 and [ids for ids, _ in eng.cache] == kept
    _check(w, prompt, rows, CHUNK)
    assert [row["id"] for row in rows.emitted(out)] == out


def _drain(dec):
    while dec.live():
        dec.finish(dec.round())


def test_the_concurrent_decoder_scores_a_prompt_alone_and_beside_a_live_decode(w):
    prompt = _prompt(N, seed=13)
    dec = MultiDecoder(w, slots=2, capacity=1024, depth=3, confidence=0.3, prefill_rows=256)
    alone = PromptProbabilities(1, len(prompt), 1)
    s = Stream(list(prompt), 1, None, draft=False, probabilities=alone, emit=lambda new: False)
    dec.admit(s)
    _drain(dec)
    assert s.error is None and s.cached == 0
    _check(w, prompt, alone, 256)

    beside = PromptProbabilities(1, len(prompt), 1)
    other = Stream(_prompt(40, seed=14), 200, None, stop_eos=False, emit=lambda new: False)
    dec.admit(other)
    dec.finish(dec.round())                                  # the other stream decodes while this prompt fills
    assert dec.live()
    s = Stream(list(prompt), 1, None, draft=False, probabilities=beside, emit=lambda new: False)
    dec.admit(s)
    _drain(dec)
    assert s.error is None and other.error is None
    _check(w, prompt, beside, 256)               # its passes share rounds with the decode, at their own widths


# -- cache_salt -----------------------------------------------------------------------------------------------------
def _run(dec, prompt, salt=None, count=6):
    got: list[int] = []
    s = Stream(list(prompt), count, None, cache_salt=salt, emit=lambda new: got.extend(new))
    dec.admit(s)
    _drain(dec)
    assert s.error is None
    return s, got


def test_the_concurrent_decoder_resumes_a_state_only_under_its_salt(w):
    prompt = _prompt(200, seed=21)
    dec = MultiDecoder(w, slots=4, capacity=1024, depth=3, confidence=0.3)
    a1, reply = _run(dec, prompt, "A")
    a2, again = _run(dec, prompt, "A")
    b1, other = _run(dec, prompt, "B")
    n1, plain = _run(dec, prompt)
    n2, _ = _run(dec, prompt)
    a3, _ = _run(dec, prompt, "A")
    assert a1.cached == b1.cached == n1.cached == 0
    assert a2.cached > len(prompt) // 2 and a2.cached == a3.cached == n2.cached
    assert reply == again == other == plain                     # a salt never changes a reply


def test_salted_states_stay_off_the_disk_and_a_salted_request_reads_none(w, tmp_path, monkeypatch):
    monkeypatch.setattr(disk_states, "MIN_TOKENS", 64)
    prompt = _prompt(300, seed=22)
    dec = MultiDecoder(w, slots=2, capacity=1024, depth=3, confidence=0.3)
    dec.disk = DiskStates(tmp_path, "k", 1 << 30)
    _run(dec, prompt, "A")
    assert dec.persist(lambda: False) == 0 and not dec.disk.entries
    _run(dec, prompt)
    assert dec.persist(lambda: False) >= 1

    restarted = MultiDecoder(w, slots=2, capacity=1024, depth=3, confidence=0.3)
    restarted.disk = DiskStates(tmp_path, "k", 1 << 30)
    salted, _ = _run(restarted, prompt + [7], "A")
    assert salted.cached == 0 and salted.disk_tokens == 0
    plain, _ = _run(restarted, prompt + [7])
    assert plain.disk_tokens > 0 and plain.cached == plain.disk_tokens


def test_the_one_stream_engine_resumes_only_its_salt_and_writes_no_salted_state(w, tmp_path, monkeypatch):
    monkeypatch.setattr(disk_states, "MIN_TOKENS", 64)
    prompt = _prompt(200, seed=23)
    eng = _engine_shim(w)
    eng.disk = DiskStates(tmp_path, "k", 1 << 30)
    cached, replies = [], []

    def ask(salt, ids=prompt):
        reply, stats = _generate(eng, ids, None, cache_salt=salt)
        cached.append(stats["cached"])
        replies.append(reply)
        return stats

    for salt in ("A", "A", "B", "B", "A"):
        ask(salt)
    assert eng.persist(lambda: False) == 0 and not eng.disk.entries
    for salt in (None, None):
        ask(salt)
    # one live cache: a request under another salt prefills afresh over it
    assert [c > 0 for c in cached] == [False, True, False, True, False, False, True]
    assert all(r == replies[0] for r in replies)                # a salt never changes a reply
    assert eng.persist(lambda: False) >= 1
    eng.cache = []                                             # only the disk holds the unsalted state now
    assert "disk_tokens" not in ask("A", prompt + [9]) and cached[-1] == 0
    eng.cache = []
    assert ask(None, prompt + [9]).get("disk_tokens", 0) > 0
