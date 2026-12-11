"""A closer belongs to the nearest opener before it: an earlier opener that never closed is text, and the real call
still parses (upstream #6031, #6068, #6124, and #6141 for LFM2). Openers inside a JSON string, a GLM key or value, a
``<parameter=`` value or Markdown code stay data."""

from __future__ import annotations

import json
import time

import pytest

from tensorfold.cuda.reply_text import close_call, open_call, parse_tool_calls
from tensorfold.server import pythonic_calls
from tensorfold.server.tools import parse_tool_calls_from_content

TOOLS = [{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {
    key: {"type": "string"}}}}} for name, key in (("lookup", "q"), ("pgrep", "pattern"), ("search", "query"))]

GLM = "<tool_call>pgrep<arg_key>pattern</arg_key><arg_value>micronucleus</arg_value></tool_call>"
XML = "<tool_call><function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n</function></tool_call>"
JSON_CALL = '<tool_call>{"name":"lookup","arguments":{"q":"fast cars"}}</tool_call>'
BOTH = (parse_tool_calls, parse_tool_calls_from_content)


def names(calls):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls or []]


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
@pytest.mark.parametrize("stray, call, want", [
    ("notes <tool_call>stray(no closer) ", GLM, ("pgrep", {"pattern": "micronucleus"})),
    ("I will run <tool_call>stray text\n", GLM, ("pgrep", {"pattern": "micronucleus"})),
    ("Trying <tool_call> tags. ", XML, ("lookup", {"q": "fast cars"})),
    ("Trying <tool_call> tags.", JSON_CALL, ("lookup", {"q": "fast cars"})),
    ("<TOOL_CALL>\n", XML, ("lookup", {"q": "fast cars"})),
], ids=["glm-no-closer", "glm-prose", "xml", "json", "upper-case"])
def test_a_stray_opener_keeps_its_text_and_the_real_call_parses(parse, stray, call, want):
    content, calls = parse(stray + call, TOOLS)
    assert names(calls) == [want]
    assert content == stray.strip()
    assert names(parse(stray + call, TOOLS, max_calls=1)[1]) == [want]


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
def test_a_closed_call_then_a_stray_opener_then_a_call(parse):
    text = GLM.replace("micronucleus", "a") + " mid <tool_call>oops " + GLM
    content, calls = parse(text, TOOLS)
    assert names(calls) == [("pgrep", {"pattern": "a"}), ("pgrep", {"pattern": "micronucleus"})]
    assert content == "mid <tool_call>oops"


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
@pytest.mark.parametrize("text, want", [
    ('<tool_call>{"name":"lookup","arguments":{"q":"<tool_call>"}}</tool_call>', {"q": "<tool_call>"}),
    ("<tool_call>lookup<arg_key>q</arg_key><arg_value>see <tool_call></arg_value></tool_call>",
     {"q": "see <tool_call>"}),
    ("<tool_call><function=lookup>\n<parameter=q>\nsee <tool_call>\n</parameter>\n</function></tool_call>",
     {"q": "see <tool_call>"}),
    ("<tool_call><function=lookup>\n<parameter=q>\nsee `<tool_call>`\n</parameter>\n</function></tool_call>",
     {"q": "see `<tool_call>`"}),
], ids=["json-string", "glm-value", "xml-parameter", "markdown-code"])
def test_an_opener_quoted_as_data_inside_a_call_stays_data(parse, text, want):
    content, calls = parse(text, TOOLS)
    assert names(calls) == [("lookup", want)] and content == ""


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
def test_a_fenced_call_after_a_stray_opener_stays_text(parse):
    text = "Trying <tool_call> tags.\n```\n" + XML + "\n```\n"
    assert parse(text, TOOLS) == (text.strip(), None)


def test_the_open_call_is_the_last_unclosed_opener():
    junked = "<tool_call>stray(no closer)<tool_call>lookup<arg_key>q</arg_key><arg_value>ok"
    assert open_call(junked) == junked.index("<tool_call>lookup")
    assert close_call(junked, TOOLS) == "</arg_value></tool_call>"
    reply = 'Trying <tool_call> tags.<tool_call>{"name":"lookup"}'
    assert close_call(reply, TOOLS) == "</tool_call>"
    # an opener inside the open call's JSON string is data: the outer call is the open one
    assert open_call('<tool_call>{"name":"lookup","arguments":{"q":"<tool_call>oops') == 0


def test_lfm2_a_stray_opener_ahead_of_a_block_loses_nothing():
    reply = 'Go <|tool_call_start|>oops <|tool_call_start|>[search(query="x")]<|tool_call_end|>'
    for parse in (pythonic_calls.parse_tool_calls, parse_tool_calls):
        content, calls = parse(reply, TOOLS)
        assert names(calls) == [("search", {"query": "x"})]
        assert content == "Go <|tool_call_start|>oops"


@pytest.mark.parametrize("pad", ["x" * 500, '{"a":' + "x" * 495], ids=["prose", "json-led"])
def test_two_thousand_stray_openers_before_one_closer_parse_quickly(pad):
    text = "".join("<tool_call>" + pad for _ in range(2_000)) + GLM
    assert len(text) > 1_000_000
    start = time.perf_counter()
    for parse in BOTH:
        assert names(parse(text, TOOLS)[1]) == [("pgrep", {"pattern": "micronucleus"})]
    assert open_call(text[:-len("</tool_call>")]) == len(text) - len(GLM)
    assert time.perf_counter() - start < 0.5
