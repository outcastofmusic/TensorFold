"""A reply max_tokens ended keeps finish_reason "length" with its calls, since it may have gone on; only a reply that
ended on its own finishes "tool_calls". The tensorfold block names the calls whose envelopes closed (upstream #4830)."""

import pytest

pytest.importorskip("jinja2")

from tests.test_cuda_server_disconnect import MESSAGES, PacedEngine, app_for
from tests.test_cuda_tool_cut import CUT_XML, WRITE, XML, reply

CALL = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
A_TXT = {"name": "write_file", "arguments": '{"path":"a.txt"}'}


def result(tmp_path, text, *, stream=False, max_tokens=None, **extra):
    app = app_for(tmp_path, PacedEngine(text))
    body = {"messages": MESSAGES, "tools": WRITE, "max_tokens": max_tokens or len(text), "stream": stream, **extra}
    return app.run(body, True, lambda d: True, prepared=app.prepare(body, True))


@pytest.mark.parametrize("stream", [False, True])
def test_a_complete_call_at_the_cap_keeps_finish_length(tmp_path, stream):
    assert reply(tmp_path, "One file.\n" + CALL, stream=stream) == ("length", "One file.", [A_TXT])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("end, extra", [("\x00", {}), ("DONE", {"stop": ["DONE"]})], ids=["end-token", "stop-string"])
def test_a_reply_that_ends_on_its_own_finishes_tool_calls(tmp_path, stream, end, extra):
    text = "One file.\n" + CALL + end                       # its last token ends it, as the cap would too
    assert reply(tmp_path, text, stream=stream, **extra) == ("tool_calls", "One file.", [A_TXT])


@pytest.mark.parametrize("stream", [False, True])
def test_the_tensorfold_block_names_the_calls_that_closed(tmp_path, stream):
    capped = result(tmp_path, "One file.\n" + CALL, stream=stream)
    assert capped["stats"]["complete_tool_calls"] == [0]
    cut = result(tmp_path, CALL + "\n" + XML[len("Sure.\n"):], stream=stream)
    assert cut["finish"] == "length" and cut["calls"][1]["function"]["arguments"] == CUT_XML
    assert cut["stats"]["complete_tool_calls"] == [0]
    ended = result(tmp_path, CALL + "\x00", stream=stream, max_tokens=len(CALL) + 1)
    assert ended["finish"] == "tool_calls" and "complete_tool_calls" not in ended["stats"]
