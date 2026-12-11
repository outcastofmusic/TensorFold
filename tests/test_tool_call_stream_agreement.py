"""Text a streamed XML call's envelope did not expect ends the envelope, so later calls still stream (upstream #6106),
and random replies of prose and calls agree whole and streamed (upstream #6058, for XML calls too)."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("jinja2")

from tensorfold.engine.tool_draft import ToolCallStreamer
from tensorfold.server.tools import parse_tool_calls_from_content
from tests.test_cuda_server_disconnect import MESSAGES, app_for

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
    "q": {"type": "string"}, "n": {"type": "integer"}, "tags": {"type": "array"}, "obj": {"type": "object"}}}}},
         {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
             "path": {"type": "string"}, "content": {"type": "string"}, "limit": {"type": "integer"}}}}}]
FIRST = "<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n</function>"
SECOND = "<tool_call>\n<function=lookup>\n<parameter=q>\nslow trains\n</parameter>\n</function>\n</tool_call>"
JUNK_BETWEEN = ("<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\nnote\n<parameter=w>\nlater\n"
                "</parameter>\n</function>\n</tool_call>")
MALFORMED = {"note-before-closer": FIRST + "note\n</tool_call>\n" + SECOND, "no-closer": FIRST + "\n" + SECOND}


class TextEngine:
    """The reply ``text``, one character a token and round; token 0 is the end token."""

    eos = (0,)
    concurrent = False

    def __init__(self, text: str):
        self.text = text

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
        for rounds, ch in enumerate(self.text[:max_tokens], 1):
            if on_tokens([ord(ch)]):
                break
        return {"rounds": rounds}


def client(tmp_path, text, *, stream):
    """The finish, content and calls a client puts together from a reply ``text`` the end token closes."""

    app = app_for(tmp_path, TextEngine(text + "\x00"))
    body = {"messages": MESSAGES, "tools": TOOLS, "max_tokens": len(text) + 1, "stream": stream}
    deltas: list[dict] = []
    result = app.run(body, True, lambda d: deltas.append(d) or True, prepared=app.prepare(body, True))
    if not stream:
        return result["finish"], result["content"], [(c["function"]["name"], c["function"]["arguments"])
                                                     for c in result["calls"] or []]
    content, calls = "", {}
    for delta in [*deltas, result["final"]]:
        content += delta.get("content", "")
        for part in delta.get("tool_calls", []):
            call = calls.setdefault(part["index"], ["", ""])
            call[0] += part.get("function", {}).get("name", "")
            call[1] += part["function"].get("arguments", "")
    for i, call in enumerate(result["calls"] or []):        # the handler's end: calls the stream did not send
        if i >= result["calls_streamed"]:
            calls[i] = [call["function"]["name"], call["function"]["arguments"]]
    return result["finish"], content.strip(), [tuple(calls[i]) for i in sorted(calls)]


def streamed(text, *, step):
    """The calls a client joins from ``ToolCallStreamer`` deltas, fed ``step`` characters at a time."""

    streamer, deltas = ToolCallStreamer(TOOLS), []
    for end in range(step, len(text) + step, step):
        deltas += streamer.feed(text[:end], finished=end >= len(text))
    calls: dict[int, list[str]] = {}
    for delta in deltas:
        for part in delta["tool_calls"]:
            call = calls.setdefault(part["index"], ["", ""])
            call[0] += part["function"].get("name", "")
            call[1] += part["function"].get("arguments", "")
    return [tuple(calls[i]) for i in sorted(calls)]


@pytest.mark.parametrize("step", [1, 7, 10_000])
@pytest.mark.parametrize("text", MALFORMED.values(), ids=MALFORMED.keys())
def test_text_the_envelope_did_not_expect_ends_it_and_the_next_call_still_streams(text, step):
    assert streamed(text, step=step) == [("lookup", '{"q":"fast cars"}'), ("lookup", '{"q":"slow trains"}')]


@pytest.mark.parametrize("text", MALFORMED.values(), ids=MALFORMED.keys())
def test_a_streamed_client_gets_the_real_call_after_a_malformed_envelope(tmp_path, text):
    _, _, calls = client(tmp_path, text, stream=True)
    assert calls[-1] == ("lookup", '{"q":"slow trains"}')
    assert [c for c in client(tmp_path, text, stream=False)[2] if c == ("lookup", '{"q":"slow trains"}')]


@pytest.mark.parametrize("step", [1, 7, 10_000])
def test_text_between_parameters_is_skipped_as_the_final_parse_skips_it(tmp_path, step):
    # the final parse keeps the parameters after the stray text, so the stream must too, or a streamed client gets
    # the call without them and the handler, having streamed the call, never corrects it
    text = JUNK_BETWEEN + SECOND
    both = [("lookup", '{"q":"fast cars","w":"later"}'), ("lookup", '{"q":"slow trains"}')]
    assert streamed(text, step=step) == both
    assert client(tmp_path, text, stream=True)[2] == client(tmp_path, text, stream=False)[2] == both


@pytest.mark.parametrize("step", [1, 10_000])
def test_a_parameter_tag_that_cannot_parse_is_skipped(tmp_path, step):
    text = FIRST.removesuffix("</function>") + "<parameter=\nbad>\nx\n</parameter>\n</function>\n</tool_call>"
    assert streamed(text, step=step) == client(tmp_path, text, stream=False)[2]


def test_a_new_call_before_any_tag_still_ends_the_envelope():
    text = FIRST.removesuffix("</function>") + "note\n" + SECOND
    assert streamed(text, step=1) == [("lookup", '{"q":"fast cars"}'), ("lookup", '{"q":"slow trains"}')]


@pytest.mark.parametrize("rest, arguments", [
    ("\n</function>\n</tool_call>", '{"q":"fast cars"}'),
    ("\n  <parameter=n>\n2\n</parameter>\n</function>\n</tool_call>", '{"q":"fast cars","n":2}'),
])
def test_a_tag_still_arriving_does_not_end_the_envelope(rest, arguments):
    assert streamed(FIRST.removesuffix("</function>") + rest, step=1) == [("lookup", arguments)]


PROSE = ["Checking.\n", "`", "``", "```\n", "~~~\n", "\n\n", "a < b ", "<", "x", " ", "\n", "<b>", "</tool_call>"]
VALUES = ["a", "pgrep -f x", "1 < 2", "`tick`", "```", "\n", ""]


CALL_FORMS = {"glm": "<tool_call>{name}<arg_key>q</arg_key><arg_value>{value}</arg_value></tool_call>",
              "xml": "<tool_call>\n<function={name}>\n<parameter=q>\n{value}\n</parameter>\n</function>\n</tool_call>"}


@pytest.mark.parametrize("form", CALL_FORMS)
def test_random_replies_of_prose_and_calls_agree_whole_and_streamed(tmp_path, form):
    # upstream's fuzz is GLM's, whose calls go out whole here; XML calls stream as deltas, which #6106 changed
    rng = random.Random(0x6031)
    with_calls = 0
    for _ in range(400):
        reply, made, quoted = "", 0, False      # code markers or a stray closer may rightly keep a call as text
        for _ in range(rng.randrange(16)):
            if rng.random() < 0.5:
                piece = rng.choice(PROSE)
                quoted = quoted or any(c in piece for c in "`~") or "tool_call" in piece
                reply += piece
            else:
                value = rng.choice(VALUES)
                quoted = quoted or any(c in value for c in "`~")
                reply += CALL_FORMS[form].format(name=rng.choice(["lookup", "write_file"]), value=value)
                made += 1
        if not quoted:
            assert len(parse_tool_calls_from_content(reply, TOOLS)[1] or []) == made, repr(reply)
        whole, stream = client(tmp_path, reply, stream=False), client(tmp_path, reply, stream=True)
        assert whole == stream, repr(reply)
        with_calls += bool(whole[2])
    assert with_calls > 200
