"""Prompt log probabilities on ``/v1/completions`` without a GPU, the two ways SparkModelBench's fidelity lane asks:
``echo: true`` with an integer ``logprobs`` (OpenAI's legacy object), then vLLM's ``prompt_logprobs``.

The stand-in engine is a bigram model: row ``i`` of its logits depends on the prompt's token ``i`` alone, so each
prompt token's log probability has an exact reference, ``log_softmax(table[prev])[token]``. Its rows go through the
real capture (``cuda.logprobs``) on the CPU, and the replies through the real formatting."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

from tests.test_cuda_admission import http_server  # noqa: E402
from tests.test_cuda_server_errors import HI, Engine, app_for, request  # noqa: E402

VOCAB = ["[UNK]", "A", "ĠB", "ĠC", "ĠD", "ĠE", "ĠF", "<end>"]
END = 7


def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


TABLE = torch.tensor([[math.sin(1.7 * r + 0.9 * c) * 3 for c in range(len(VOCAB))] for r in range(len(VOCAB))])
TABLE[:, 3] = TABLE[:, 2]                              # two tied columns: a shared rank


def reference(prompt):
    rows = torch.log_softmax(TABLE[torch.tensor(prompt[:-1])], dim=-1)
    return [float(rows[i, t]) for i, t in enumerate(prompt[1:])]


def ranks(prompt):
    logits = TABLE[torch.tensor(prompt[:-1])]
    return [int((logits[i] > logits[i, t]).sum()) + 1 for i, t in enumerate(prompt[1:])]


class Bigram(Engine):
    eos = (END,)
    supports_logprobs = scores_prompts = True

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, probabilities=None):
        from tensorfold.cuda.logprobs import capture, prompt_rows

        self.calls.append({"prompt": list(prompt), "draft": draft, "probabilities": probabilities})
        if getattr(probabilities, "prompt", False):
            logits = TABLE[torch.tensor(prompt)].contiguous()
            for start in range(0, len(prompt), 3):              # in blocks, as a prompt pass hands them over
                prompt_rows(logits[start:start + 3], prompt, start, probabilities)
        last, out = prompt[-1], []
        for pos in range(len(prompt), len(prompt) + max_tokens):
            row = TABLE[last:last + 1].contiguous()
            token = int(row.argmax())
            if probabilities is not None:
                capture(row, [token], [pos], probabilities)
            out.append(token)
            if on_tokens([token]) or token == END:
                break
            last = token
        return {"cached": 0}


class Plain(Bigram):
    scores_prompts = False


def bigram_app(tmp_path, engine=Bigram):
    app = app_for(tmp_path)
    app.engine = engine()
    app.tok = tokenizer()
    return app


def complete(app, body):
    with http_server(app) as port:
        status, _, text = request(port, {"max_tokens": 1, "temperature": 0, **body}, chat=False)
    return status, json.loads(text)


PROMPT = "A B C D E F B C"
IDS = [1, 2, 3, 4, 5, 6, 2, 3]


def fidelity_rows(reply, mode):
    """The rows SparkModelBench's fidelity lane reads (its ``_extract_echo_logprobs`` and ``_extract_prompt_logprobs``,
    restated): the prompt's values, ``usage.prompt_tokens`` long."""

    choice, n = reply["choices"][0], reply["usage"]["prompt_tokens"]
    if mode == "echo":
        return choice["logprobs"]["token_logprobs"][:n]
    rows = []
    for row in choice["prompt_logprobs"]:
        assert row is None or len(row) == 1          # the lane refuses a row of several entries at prompt_logprobs=0
        rows.append(None if row is None else next(iter(row.values()))["logprob"])
    return rows[:n]


@pytest.mark.parametrize("prompt", [PROMPT, IDS])
def test_echo_with_integer_logprobs_lists_the_prompt_then_the_reply(tmp_path, prompt):
    app = bigram_app(tmp_path)
    status, reply = complete(app, {"prompt": prompt, "echo": True, "logprobs": 1})
    assert status == 200, reply
    choice = reply["choices"][0]
    reply_token = int(TABLE[IDS[-1]].argmax())
    assert reply["usage"]["prompt_tokens"] == len(IDS)
    assert choice["text"] == PROMPT + app.tok.decode([reply_token])
    lp = choice["logprobs"]
    assert lp["tokens"] == [app.tok.decode([t]) for t in IDS + [reply_token]]
    assert lp["token_logprobs"][0] is None and lp["top_logprobs"][0] is None
    assert lp["token_logprobs"][1:len(IDS)] == pytest.approx(reference(IDS), abs=1e-5)
    last = float(torch.log_softmax(TABLE[IDS[-1]], -1)[reply_token])
    assert lp["token_logprobs"][-1] == pytest.approx(last, abs=1e-5)
    assert all(len(top) in (1, 2) for top in lp["top_logprobs"][1:])          # the token and one alternative
    assert lp["text_offset"] == [sum(len(t) for t in lp["tokens"][:i]) for i in range(len(lp["tokens"]))]
    assert fidelity_rows(reply, "echo")[1:] == pytest.approx(reference(IDS), abs=1e-5)
    call = app.engine.calls[0]
    assert call["draft"] is False and call["prompt"] == IDS                   # a fresh prefill scores every row


def test_prompt_logprobs_zero_lists_each_prompt_token_alone_with_its_rank(tmp_path):
    app = bigram_app(tmp_path)
    status, reply = complete(app, {"prompt": PROMPT, "prompt_logprobs": 0})
    assert status == 200, reply
    choice = reply["choices"][0]
    assert choice["logprobs"] is None and choice["text"] == app.tok.decode([int(TABLE[IDS[-1]].argmax())])
    rows = choice["prompt_logprobs"]
    assert rows[0] is None and len(rows) == len(IDS)
    for row, token, value, rank in zip(rows[1:], IDS[1:], reference(IDS), ranks(IDS)):
        assert list(row) == [str(token)]
        assert row[str(token)]["logprob"] == pytest.approx(value, abs=1e-5)
        assert row[str(token)]["rank"] == rank
        assert row[str(token)]["decoded_token"] == app.tok.decode([token])
    assert fidelity_rows(reply, "prompt_logprobs")[1:] == pytest.approx(reference(IDS), abs=1e-5)


def test_prompt_logprobs_lists_alternatives_ranked_from_one(tmp_path):
    app = bigram_app(tmp_path)
    status, reply = complete(app, {"prompt": IDS, "prompt_logprobs": 2, "logprobs": 0})
    assert status == 200, reply
    for row, prev, token, rank in zip(reply["choices"][0]["prompt_logprobs"][1:], IDS, IDS[1:], ranks(IDS)):
        logits = torch.log_softmax(TABLE[prev], -1).tolist()
        best = sorted(range(len(VOCAB)), key=lambda t: (-logits[t], t))[:2]     # ties: the lower id first
        assert list(row) == [str(token)] + [str(t) for t in best if t != token]
        assert row[str(token)]["rank"] == rank
        for i, alt in enumerate(best, start=1):
            assert row[str(alt)]["logprob"] == pytest.approx(logits[alt], abs=1e-5)
            assert alt == token or row[str(alt)]["rank"] == i
    lp = reply["choices"][0]["logprobs"]                    # logprobs 0: the reply's own token, no alternatives
    assert lp["token_logprobs"][0] is not None and all(len(top) == 1 for top in lp["top_logprobs"])


def test_echo_alone_returns_the_prompt_without_scoring_it(tmp_path):
    app = bigram_app(tmp_path, Plain)
    status, reply = complete(app, {"prompt": PROMPT, "echo": True, "max_tokens": 2})
    assert status == 200, reply
    assert reply["choices"][0]["text"].startswith(PROMPT) and reply["choices"][0]["logprobs"] is None
    assert app.engine.calls[0]["probabilities"] is None and app.engine.calls[0]["draft"] is True


def test_reply_logprobs_without_echo(tmp_path):
    app = bigram_app(tmp_path, Plain)
    status, reply = complete(app, {"prompt": IDS, "logprobs": 1, "max_tokens": 3})
    assert status == 200, reply
    lp = reply["choices"][0]["logprobs"]
    assert len(lp["tokens"]) == len(lp["token_logprobs"]) >= 1 and None not in lp["token_logprobs"]
    assert app.engine.calls[0]["draft"] is True                      # no prompt rows: drafts and kept states stay


@pytest.mark.parametrize("fields", [{"echo": True, "logprobs": 1}, {"prompt_logprobs": 0}])
def test_an_engine_that_cannot_score_prompts_refuses_cleanly(tmp_path, fields):
    app = bigram_app(tmp_path, Plain)
    status, reply = complete(app, {"prompt": IDS, **fields})
    assert status == 400 and "prompt logprobs" in reply["error"]["message"]
    assert app.engine.calls == []


@pytest.mark.parametrize("fields, name", [({"logprobs": True}, "logprobs"), ({"logprobs": 21}, "logprobs"),
                                        ({"logprobs": -1}, "logprobs"), ({"prompt_logprobs": 1.5}, "prompt_logprobs"),
                                        ({"prompt_logprobs": True}, "prompt_logprobs"),
                                        ({"echo": "yes"}, "echo"), ({"logprobs": 1, "top_logprobs": 2}, "top_logprobs"),
                                        ({"echo": True, "logprobs": 1, "stream": True}, "unstreamed"),
                                        ({"prompt_logprobs": 0, "stop": ["x"]}, "stop")])
def test_malformed_or_unaligned_completion_fields_are_refused(tmp_path, fields, name):
    app = bigram_app(tmp_path)
    status, reply = complete(app, {"prompt": IDS, **fields})
    assert status == 400 and name in reply["error"]["message"], reply
    assert app.engine.calls == []


@pytest.mark.parametrize("fields", [{"prompt_logprobs": 0}, {"echo": True}])
def test_a_chat_request_refuses_the_completion_fields(tmp_path, fields):
    app = bigram_app(tmp_path)
    with http_server(app) as port:
        status, _, text = request(port, {"messages": HI, **fields})
    assert status == 400 and "/v1/completions" in json.loads(text)["error"]["message"]
    assert app.engine.calls == []


def test_capture_on_the_cpu_matches_log_softmax_and_counts_ties_as_one_rank():
    from tensorfold.cuda.logprobs import capture
    from tensorfold.engine.probabilities import PromptProbabilities

    rows = PromptProbabilities(3, 5, 1)
    logits = TABLE[[0, 1, 5, 5]].contiguous()
    capture(logits, [3, 2, 2, 3], [1, 2, 3, 4], rows)          # tokens 2 and 3 score the same in every row
    want = torch.log_softmax(logits, -1)
    for pos, (r, t) in enumerate([(0, 3), (1, 2), (2, 2), (3, 3)], start=1):
        assert rows.rows[pos]["logprob"] == pytest.approx(float(want[r, t]), abs=1e-6)
        assert rows.rows[pos]["rank"] == int((logits[r] > logits[r, t]).sum()) + 1
    assert rows.rows[3]["rank"] == rows.rows[4]["rank"]
