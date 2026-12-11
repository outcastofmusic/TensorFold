"""A JSON-led call payload ends at the first ``</tool_call>`` outside its strings, and a value read as JSON refuses
NaN, Infinity and -Infinity, which no client's JSON parser reads (upstream #4378)."""

from __future__ import annotations

import json

import pytest

from tensorfold.cuda.reply_text import close_call, open_call, parse_tool_calls
from tensorfold.server.tools import parse_tool_calls_from_content

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
    "q": {}}}}}]
BOTH = (parse_tool_calls, parse_tool_calls_from_content)


def names(calls):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls or []]


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
@pytest.mark.parametrize("max_calls", [None, 1])
@pytest.mark.parametrize("payload, q", [
    ('{"name":"lookup","arguments":{"q":"x</tool_call>y"}}', "x</tool_call>y"),
    ('\n  {"name":"lookup","arguments":{"q":"a \\" </TOOL_CALL> b"}}\n', 'a " </TOOL_CALL> b'),
    ('{"name":"lookup","arguments":{"q":{"a":["</tool_call>"]}}}', {"a": ["</tool_call>"]}),
], ids=["string", "escaped-quote", "nested"])
def test_a_closer_quoted_in_a_json_string_is_data(parse, max_calls, payload, q):
    content, calls = parse("Sure.<tool_call>" + payload + "</tool_call>", TOOLS, max_calls=max_calls)
    assert names(calls) == [("lookup", {"q": q})] and content == "Sure."


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
def test_payloads_not_led_by_json_still_end_at_the_first_closer(parse):
    text = '<tool_call>lookup<arg_key>q</arg_key><arg_value>"</arg_value></tool_call> and <tool_call>{"q":1} done'
    content, calls = parse(text, TOOLS)
    assert names(calls) == [("lookup", {"q": '"'})] and content == 'and <tool_call>{"q":1} done'


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
def test_a_json_string_that_never_closes_holds_the_rest_of_the_reply(parse):
    text = '<tool_call>{"name":"lookup","arguments":{"q":"open <tool_call>{"name":"lookup"}</tool_call>'
    assert parse(text, TOOLS) == (text, None)


def test_the_open_call_is_the_one_whose_string_holds_the_closer():
    partial = '<tool_call>{"name":"lookup","arguments":{"q":"x</tool_call>'
    assert open_call(partial) == 0
    assert close_call(partial + 'y"}}', TOOLS) == "</tool_call>"


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
@pytest.mark.parametrize("payload", [
    '{"name":"lookup","arguments":{"q":{"nested":NaN}}}',
    '{"name":"lookup","arguments":{"q":Infinity}}',
    '{"name":"lookup","arguments":{"q":[-Infinity]}}',
    '{"name":"lookup","arguments":"{\\"q\\":NaN}"}',
    '{"function":{"name":"lookup","arguments":{"q":NaN}}}',
])
def test_a_non_finite_json_value_keeps_the_call_as_text_under_auto(parse, payload):
    text = "<tool_call>" + payload + "</tool_call>"
    assert parse(text, TOOLS) == (text, None)
    assert parse(text, TOOLS, max_calls=1)[1] is None


def test_a_bare_json_call_with_a_non_finite_value_is_content():
    text = '{"name":"lookup","arguments":{"q":NaN}}'
    assert parse_tool_calls_from_content(text, TOOLS) == (text, None)


@pytest.mark.parametrize("parse", BOTH, ids=["cuda", "server"])
def test_text_that_spells_nan_stays_a_string(parse):
    _, calls = parse('<tool_call>{"name":"lookup","arguments":{"q":"NaN"}}</tool_call>', TOOLS)
    assert names(calls) == [("lookup", {"q": "NaN"})]
