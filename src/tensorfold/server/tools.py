"""Normalize tool specs and choices, then parse model tool calls into complete or streamed OpenAI responses."""

from __future__ import annotations

import functools
import json
import re
import uuid
from typing import Any

from tensorfold.server.code_spans import PENDING, Quoted
from tensorfold.tool_parameters import decode_parameter, parameter_schemas

def tool_spec_name(tool: dict[str, Any]) -> str:
    function = tool.get("function") if isinstance(tool, dict) else None
    if isinstance(function, dict):
        return str(function.get("name") or "").strip()
    return str(tool.get("name") or "").strip() if isinstance(tool, dict) else ""


def normalize_tool_specs(tools: Any) -> list[dict[str, Any]]:
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    normalized: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"tools[{index}] must be an object")
        if not tool_spec_name(tool):
            raise ValueError(f"tools[{index}] must include a function name")
        normalized.append(tool)
    return normalized


def tool_choice_disables_tools(tool_choice: Any) -> bool:
    if tool_choice is None:
        return False
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() == "none"
    if isinstance(tool_choice, dict):
        value = tool_choice.get("type") or tool_choice.get("mode")
        return isinstance(value, str) and value.strip().lower() == "none"
    return False


def tool_choice_requires_call(tool_choice: Any) -> bool:
    """OpenAI's "required" or a named function: the reply must call a tool."""

    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() == "required"
    if isinstance(tool_choice, dict):
        value = str(tool_choice.get("type") or tool_choice.get("mode") or "").strip().lower()
        return value == "required" or (value == "function" and isinstance(tool_choice.get("function"), dict))
    return False


def validate_tool_choice(tools: list[dict[str, Any]], tool_choice: Any) -> None:
    if not isinstance(tool_choice, dict):
        return
    if str(tool_choice.get("type") or "").lower() != "function":
        return
    function = tool_choice.get("function")
    if not isinstance(function, dict):
        raise ValueError("tool_choice function must include a function object")
    requested = str(function.get("name") or "").strip()
    if not requested:
        raise ValueError("tool_choice function must include a name")
    known = {tool_spec_name(tool) for tool in tools}
    if requested not in known:
        raise ValueError(f"tool_choice requested unknown tool '{requested}'")


def active_tool_specs(tools: Any, tool_choice: Any) -> list[dict[str, Any]]:
    """The tools the template offers: none for "none", only the named one for a named function."""

    specs = normalize_tool_specs(tools)
    if tool_choice_disables_tools(tool_choice):
        return []
    if not specs:
        if tool_choice_requires_call(tool_choice):
            raise ValueError("tool_choice requires a tool call, but the request offers no tools")
        return []
    validate_tool_choice(specs, tool_choice)
    if isinstance(tool_choice, dict) and str(tool_choice.get("type") or "").lower() == "function":
        named = str(tool_choice["function"].get("name") or "").strip()
        return [tool for tool in specs if tool_spec_name(tool) == named]
    return specs


# A call envelope's opener and closer; ``_blocks`` pairs them. The namespaced closer's NAME must equal its opener's.
_CALL_OPEN_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_CALL_CLOSE_RE = re.compile(r"</tool_call>", re.IGNORECASE)
_NAMESPACED_OPEN_RE = re.compile(r"<([A-Za-z_][\w.-]*):tool_call>", re.IGNORECASE)
_NAMESPACED_CLOSE_RE = re.compile(r"</([\w.-]*):tool_call>", re.IGNORECASE)
_TOOL_FUNCTION_BLOCK_RE = re.compile(
    r"^\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*$",
    re.IGNORECASE | re.DOTALL,
)
_PARAMETER_OPEN_RE = re.compile(r"<parameter=([^>\s]+)>", re.IGNORECASE)
_PARAMETER_CLOSE_RE = re.compile(r"</parameter>", re.IGNORECASE)
# Gemma 4: <|tool_call>call:NAME{key:value,...}<tool_call|>, and the 26B's bare :NAME{...}. Keys bare, strings between <|"|>.
_GEMMA_OPEN_RE, _GEMMA_CLOSE_RE = re.compile(r"<\|tool_call>"), re.compile(r"<tool_call\|>")
_GEMMA_CALL_RE = re.compile(r"^(?:call)?:([\w.-]+)\s*(\{.*\})$", re.DOTALL)
_GEMMA_STRING_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
_GEMMA_KEY_RE = re.compile(r"(?<=[{,])\s*([A-Za-z_][\w-]*)\s*:")
# DeepSeek-V4's DSML: one <｜DSML｜tool_calls> block holds invokes of named parameters, string="false" ones as JSON
_DSML_BLOCK_RE = re.compile(r"<｜DSML｜tool_calls>(.*?)</｜DSML｜tool_calls>", re.DOTALL)
_DSML_OPEN_RE, _DSML_CLOSE_RE = re.compile(r"<｜DSML｜tool_calls>"), re.compile(r"</｜DSML｜tool_calls>")
_DSML_INVOKE_OPEN_RE, _DSML_INVOKE_CLOSE_RE = re.compile(r'<｜DSML｜invoke name="([^"]*)">'), re.compile(r"</｜DSML｜invoke>")
_DSML_PARAM_OPEN_RE = re.compile(r'<｜DSML｜parameter name="([^"]*)" string="(true|false)">')
_DSML_PARAM_CLOSE_RE = re.compile(r"</｜DSML｜parameter>")
_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_MISSING = object()


def _tool_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if isinstance(value, str):
        document = value.strip()
        if not document:
            return {}
        arguments = json.loads(document)
        if isinstance(arguments, dict):
            return arguments
    raise ValueError("tool_call arguments must be a JSON object")


def _loose_tool_arguments(payload: dict[str, Any], explicit: Any) -> Any:
    if explicit is not _MISSING:
        return explicit
    return {
        key: value
        for key, value in payload.items()
        if key not in {"name", "tool", "function", "call", "type"}
    }


# GLM-4.5 and later (GLM-5.3-Flash): <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
_GLM_NAME_RE = re.compile(r"[\w.:-]+")
_GLM_TAG_RE = re.compile(r"</?arg_(?:key|value)>")
_GLM_KEY_END_RE = re.compile(r"</arg_key>")
_GLM_VALUE_AFTER_RE = re.compile(r"\s*<arg_value>")


def repair_glm_keys(block: str) -> str:
    """A GLM call whose ``<arg_key>`` the model wrote as whitespace gets it back before the word ahead of each lone
    ``</arg_key>``; any other block comes back as written (upstream TensorFold 1.0.9, #761)."""

    if block.count("</arg_key>") <= block.count("<arg_key>"):
        return block
    out: list[str] = []
    copied, prev, prev_end = 0, None, 0
    for tag in _GLM_TAG_RE.finditer(block):
        if tag.group(0) == "</arg_key>" and prev in (None, "</arg_value>"):
            end = tag.start()
            while end > prev_end and block[end - 1].isspace():
                end -= 1
            word = end
            while word > prev_end and not block[word - 1].isspace():
                word -= 1
            # no word, or (before any tag) no name left ahead of the word: not a key to put back
            if word == end or (prev is None and not block[prev_end:word].strip()):
                return block
            out += [block[copied:word], "<arg_key>"]
            copied = word
        prev, prev_end = tag.group(0), tag.end()
    return "".join(out) + block[copied:]


def parse_glm_tool_call_block(block: str, tools: Any, *, complete: bool = False) -> tuple[str, dict[str, Any]] | None:
    """GLM's call in a ``<tool_call>`` block, or None, values typed by the offered tool's schema (both servers)."""

    return _parse_glm_payload(block, parameter_schemas(tools), complete=complete)


def _parse_glm_payload(block: str, schemas: dict[str, dict[str, Any]] | None, *,
                       complete: bool = False) -> tuple[str, dict[str, Any]] | None:
    """A GLM call (the bare name without arguments), values decoded as Qwen's so a history renders as written."""

    name, found, rest = repair_glm_keys(block).partition("<arg_key>")
    name = name.strip()
    if _GLM_NAME_RE.fullmatch(name) is None:
        return None
    rest = found + rest
    pairs, left = _glm_args(rest)
    if complete and left.strip():
        return None
    # a value that never closes, or runs into the next pair, is malformed: the call stays text (upstream #2801).
    # Read to the next closer, it would carry the next pair's markup as valid JSON with corrupt arguments.
    if "<arg_value>" in left or any("<arg_key>" in value for _, value in pairs):
        return None
    schema = (schemas or {}).get(name.lower(), {})
    return name, {key.strip(): decode_parameter(value, schema.get(key.strip(), {}), python=False)
                  for key, value in pairs}


def _glm_args(text: str) -> tuple[list[tuple[str, str]], str]:
    """Each ``<arg_key>K</arg_key><arg_value>V</arg_value>`` pair in ``text`` (whitespace allowed between the two tags)
    and the text outside the pairs, in linear time (upstream #883).

    A key runs to the first ``</arg_key>`` an ``<arg_value>`` follows, its value to the next ``</arg_value>``, as the
    lazy groups of the regex it replaced did (kept in its test). That regex retried every later ``</arg_key>`` from
    every ``<arg_key>``, so a call of many keys without values took 6.1 s at 8,000 keys; each position here moves
    forward only.
    """

    ends = [m.start() for m in _GLM_KEY_END_RE.finditer(text) if _GLM_VALUE_AFTER_RE.match(text, m.end())]
    pairs: list[tuple[str, str]] = []
    left: list[str] = []
    at = e = 0
    while (start := text.find("<arg_key>", at)) >= 0:
        key = start + len("<arg_key>")
        while e < len(ends) and ends[e] < key:
            e += 1
        if e == len(ends):
            break
        value = _GLM_VALUE_AFTER_RE.match(text, ends[e] + len("</arg_key>")).end()
        stop = text.find("</arg_value>", value)
        if stop < 0:                               # no later key's value closes either
            break
        pairs.append((text[key:ends[e]], text[value:stop]))
        left.append(text[at:start])
        at = stop + len("</arg_value>")
    left.append(text[at:])
    return pairs, "".join(left)


def _parse_gemma_call(block: str) -> tuple[str, dict[str, Any]] | None:
    """Gemma 4's ``call:NAME{...}`` or bare ``:NAME{...}`` as (name, arguments). Strings become JSON, bare keys quoted."""

    match = _GEMMA_CALL_RE.match(block)
    if match is None:
        return None
    strings: list[str] = []

    def keep(found: re.Match[str]) -> str:
        strings.append(found.group(1))
        return f"\x00{len(strings) - 1}\x00"

    text = _GEMMA_KEY_RE.sub(lambda found: f'"{found.group(1)}":', _GEMMA_STRING_RE.sub(keep, match.group(2)))
    for index, value in enumerate(strings):
        text = text.replace(f"\x00{index}\x00", json.dumps(value, ensure_ascii=False))
    return match.group(1), _tool_json_object(text)


def _parse_tool_call_payload(block: str, schemas: dict[str, dict[str, Any]] | None = None, *, complete: bool = False) -> tuple[str, dict[str, Any]] | None:
    gemma = _parse_gemma_call(block) if block.startswith(("call:", ":")) else None
    if gemma is not None:
        return gemma
    try:
        payload = json.loads(block)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, list):
        for item in payload:
            parsed = _parse_tool_call_payload(json.dumps(item, ensure_ascii=False), complete=complete)
            if parsed is not None:
                return parsed
        return None
    if isinstance(payload, dict):
        function = payload.get("function")
        if isinstance(function, dict):
            name = function.get("name") or function.get("tool") or function.get("function")
            explicit_arguments = function.get(
                "arguments",
                function.get("args", function.get("parameters", _MISSING)),
            )
            arguments = _loose_tool_arguments(function, explicit_arguments)
        else:
            name = (
                payload.get("name")
                or payload.get("tool")
                or payload.get("function")
                or payload.get("call")
            )
            explicit_arguments = payload.get(
                "arguments",
                payload.get("args", payload.get("parameters", _MISSING)),
            )
            arguments = _loose_tool_arguments(payload, explicit_arguments)
        name_text = str(name or "").strip()
        if not name_text:
            raise ValueError("tool_call is missing a function name")
        arguments = _tool_json_object(arguments)
        json.dumps(arguments, allow_nan=False)      # NaN or Infinity read as JSON: no client parses it (upstream #4378)
        return name_text, arguments

    match = _TOOL_FUNCTION_BLOCK_RE.match(block)
    if match is None:
        if payload is None and not block.lstrip().startswith(("{", "[", "<")):
            return _parse_glm_payload(block, schemas, complete=complete)
        return None
    name = match.group(1).strip()
    arguments: dict[str, Any] = {}
    body = match.group(2)
    parameters, rest = tool_parameters(body)
    if complete and rest.strip():
        return None
    for key, value in parameters:
        schema = (schemas or {}).get(name.lower(), {}).get(key, {})
        arguments[key] = decode_parameter(value, schema)
    if not name:
        raise ValueError("tool_call is missing a function name")
    return name, arguments


def _parse_dsml_calls(block: str) -> list[tuple[str, dict[str, Any]]] | None:
    """Every invoke of a DSML block as (name, arguments), or None when anything in it is not a well-formed invoke."""

    invokes, rest = _tagged(block, _DSML_INVOKE_OPEN_RE, _DSML_INVOKE_CLOSE_RE)
    if not invokes or rest.strip():
        return None
    calls = []
    for invoke, body in invokes:
        params, rest = _tagged(body, _DSML_PARAM_OPEN_RE, _DSML_PARAM_CLOSE_RE)
        if rest.strip():
            return None
        arguments: dict[str, Any] = {}
        for param, value in params:
            if param.group(2) == "true":
                arguments[param.group(1)] = value
                continue
            try:
                arguments[param.group(1)] = json.loads(value)
            except json.JSONDecodeError:
                return None
        calls.append((invoke.group(1).strip(), arguments))
    return calls


def _strip_json_fence(text: str) -> str:
    match = _JSON_FENCE_RE.match(text)
    if match is None:
        return text
    return match.group(1).strip()


def _openai_tool_call(raw_name: str, arguments: dict[str, Any], known: dict[str, str]) -> dict[str, Any]:
    name = known.get(raw_name.lower())
    if name is None:
        raise ValueError(f"unknown tool '{raw_name}'")
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(
                arguments,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    }


def _parse_bare_json_tool_calls(text: str, known: dict[str, str], *, max_calls: int | None = None) -> list[dict[str, Any]] | None:
    stripped = _strip_json_fence(text.strip())
    if not stripped or stripped[0] not in "[{":
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    payloads = payload if isinstance(payload, list) else [payload]
    calls: list[dict[str, Any]] = []
    for item in payloads:
        if max_calls is not None and len(calls) >= max_calls:
            break
        if not isinstance(item, dict):
            return None
        try:
            parsed = _parse_tool_call_payload(json.dumps(item, ensure_ascii=False), complete=max_calls is not None)
        except (ValueError, TypeError):
            if max_calls is None:
                return None           # JSON that is not a call (a structured answer) is the reply's content
            continue
        if parsed is None:
            return None
        raw_name, arguments = parsed
        if raw_name.lower() not in known:
            return None
        calls.append(_openai_tool_call(raw_name, arguments, known))
    return calls or None


def _namespace(m: re.Match[str]) -> str:
    """A namespaced opener's or closer's NAME as the old regex's ``\\1`` under IGNORECASE compared it: each
    character's simple lowercase. ``str.lower`` differs only for U+0130, which it writes as two characters."""

    return "".join("i" if ch == "\u0130" else ch.lower() for ch in m.group(1))


# Data inside a call that runs to its closer: an opener in a GLM key or value or an XML parameter is the value's text
_DATA_CLOSERS = {"value": re.compile(r"</arg_value>", re.IGNORECASE), "key": re.compile(r"</arg_key>", re.IGNORECASE),
                 "parameter": re.compile(r"</parameter>", re.IGNORECASE)}
_JSON_LED_RE = re.compile(r"\s*[{\[]")
_JSON_STRING_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"?', re.DOTALL)     # one that never closes runs to the end


@functools.cache
def _inside_call(opener: re.Pattern[str], json_led: bool) -> re.Pattern[str]:
    """What ``_opened_before`` stops at: a JSON string (in a JSON-led payload), a data span's opener, or ``opener``."""

    strings = rf"(?P<string>{_JSON_STRING_RE.pattern})|" if json_led else ""
    return re.compile(rf"{strings}(?P<value>(?i:<arg_value>))|(?P<key>(?i:<arg_key>))|"
                      rf"(?P<parameter>(?i:<parameter=)[^>]*>)|(?P<opener>{opener.pattern})", opener.flags | re.DOTALL)


def _opened_before(text: str, at: int, end: int, opener: re.Pattern[str] = _CALL_OPEN_RE,
                  quoted: Quoted | None = None) -> int | None:
    """Where an ``opener`` of the same family starts between ``at`` (past an opener) and ``end`` (the closer that
    would pair with it), or None. That nearer opener owns the closer, and the earlier one never closed: it is text
    (upstream #6031). An opener inside a JSON-led payload's strings, a GLM key or value, a ``<parameter=`` value or
    Markdown code is data, so a fix for stray openers never makes a quoted one live."""

    scan = _inside_call(opener, _JSON_LED_RE.match(text, at, end) is not None)
    while (m := scan.search(text, at, end)) is not None:
        at = m.end()
        if m.lastgroup == "string":
            continue
        code = quoted.check(m.start()) if quoted is not None else None
        if code not in (None, PENDING):
            at = max(at, code)
            continue
        if m.lastgroup in _DATA_CLOSERS:
            close = _DATA_CLOSERS[m.lastgroup].search(text, m.end())
            if close is None:
                return None
            at = close.end()
            continue
        return m.start()
    return None


def _json_closer(text: str, at: int, closers: list[tuple[int, int]], e: int) -> int:
    """The index in ``closers`` (spans in order, ``e`` the first past ``at``) of the closer that ends a payload
    starting at ``at``: ``e``, or for a payload led by ``{`` or ``[`` the first closer outside its JSON strings
    (upstream #4378). ``len(closers)`` when a string holds every one left."""

    if e == len(closers) or (lead := _JSON_LED_RE.match(text, at, closers[e][0])) is None:
        return e
    pos = lead.end()
    while e < len(closers) and (quote := text.find('"', pos, closers[e][0])) >= 0:
        pos = _JSON_STRING_RE.match(text, quote).end()
        while e < len(closers) and closers[e][0] < pos:
            e += 1
    return e


def call_close(text: str, at: int, closers: list[tuple[int, int]], e: int,
               opener: re.Pattern[str] = _CALL_OPEN_RE, quoted: Quoted | None = None, *,
               json_strings: bool = True) -> tuple[int, int | None]:
    """(the index in ``closers``, spans in order and ``e`` the first past ``at``, of the closer that ends the payload
    starting at ``at``, else ``len(closers)``; where a nearer ``opener`` before that closer starts, else None).

    With ``json_strings`` a JSON-led payload's closer is the first outside its strings (upstream #4378). Openers
    before the first closer are looked for first, so a run of stray openers is read once: the JSON scan to a later
    closer runs only for a payload without one."""

    first = closers[e][0] if e < len(closers) else len(text)
    nearer = _opened_before(text, at, first, opener, quoted)
    close = e if nearer is not None or not json_strings else _json_closer(text, at, closers, e)
    if close == e:
        return close, nearer
    return close, _opened_before(text, at, closers[close][0] if close < len(closers) else len(text), opener, quoted)


def _pairs(text: str, opener: re.Pattern[str], closer: re.Pattern[str],
           key=lambda m: "", quoted: Quoted | None = None, *,
           nearest: bool = False, json_strings: bool = False) -> list[tuple[re.Match[str], int, int]]:
    """(opener match, closer start, closer end) of each block that runs from an ``opener`` match to the first
    ``closer`` match after it with the same ``key``, in order; an opener inside an earlier block is part of it, and
    with ``quoted`` one in Markdown code is prose (upstream #3588). With ``nearest``, a closer belongs to the nearest
    opener before it (``_opened_before``), and an earlier opener without a closer of its own is text (upstream #6031).
    With ``json_strings`` too, a JSON-led payload ends at its first closer outside a string (``call_close``), and one
    whose string never closes holds the rest of the reply.

    This is what the lazy regex ``opener\\s*(.*?)\\s*closer`` found (upstream #913), but that regex searched the rest
    of the reply again from every opener without a closer: 2,000 of them in 1 MB took 10 s, holding the GIL. Here
    each closer is found once, and each key's list is passed in order."""

    closers: dict[str, list[tuple[int, int]]] = {}
    for m in closer.finditer(text):
        closers.setdefault(key(m), []).append(m.span())
    passed: dict[str, int] = {}
    found: list[tuple[re.Match[str], int, int]] = []
    at = 0
    for m in opener.finditer(text):
        if m.start() < at or (quoted is not None and quoted.check(m.start()) is not None):
            continue
        name = key(m)
        spans, e = closers.get(name, []), passed.get(name, 0)
        while e < len(spans) and spans[e][0] < m.end():
            e += 1
        passed[name] = e
        if e < len(spans):
            close, nearer = (call_close(text, m.end(), spans, e, opener, quoted, json_strings=json_strings)
                             if nearest else (e, None))
            if close == len(spans):     # a JSON string that never closes holds the rest of the reply
                break
            if nearer is not None:
                at = nearer             # the stray opener's text is prose: Markdown is read on through it
                continue
            found.append((m, *spans[close]))
            at = spans[close][1]
            if quoted is not None:
                quoted.jump(at)
    return found


def _blocks(text: str, opener: re.Pattern[str], closer: re.Pattern[str],
            key=lambda m: "", quoted: Quoted | None = None, *, nearest: bool = False,
            json_strings: bool = False) -> list[tuple[int, int, str]]:
    """(start, end, body) of each block ``_pairs`` finds."""

    return [(m.start(), end, text[m.end():start])
            for m, start, end in _pairs(text, opener, closer, key, quoted, nearest=nearest, json_strings=json_strings)]


def _tagged(text: str, opener: re.Pattern[str], closer: re.Pattern[str]) -> tuple[list[tuple[re.Match[str], str]], str]:
    """(opener match, body) of each block ``_pairs`` finds, and the text outside them all."""

    blocks, rest, at = [], [], 0
    for m, start, end in _pairs(text, opener, closer):
        blocks.append((m, text[m.end():start]))
        rest.append(text[at:m.start()])
        at = end
    rest.append(text[at:])
    return blocks, "".join(rest)


def tool_parameters(body: str) -> tuple[list[tuple[str, str]], str]:
    """Each ``<parameter=KEY>`` block of a call body as (key, value), and the text outside them. One framing newline
    comes off each side of a value, and the rest of its whitespace stays, so resent history matches the tokens."""

    blocks, rest = _tagged(body, _PARAMETER_OPEN_RE, _PARAMETER_CLOSE_RE)
    parameters = []
    for m, value in blocks:
        parameters.append((m.group(1).strip(), value.removeprefix("\n").removesuffix("\n")))
    return parameters, rest


def tool_call_blocks(text: str) -> list[tuple[int, int, str]]:
    """(start, end, body) of each ``<tool_call>`` ... ``</tool_call>`` block in ``text`` (any case) outside Markdown
    code, in order. A closer belongs to the nearest opener before it (upstream #6031), and one inside a JSON-led
    payload's string is data (upstream #4378)."""

    return _blocks(text, _CALL_OPEN_RE, _CALL_CLOSE_RE, quoted=Quoted(text), nearest=True, json_strings=True)


def _envelopes(text: str) -> list[tuple[int, int, str]]:
    """(start, end, payload) of each tool-call block in order; a block inside an earlier one is part of it."""

    found = sorted([(s, e, body.strip()) for s, e, body in tool_call_blocks(text)]
                   + [(s, e, body.strip()) for s, e, body in
                      _blocks(text, _NAMESPACED_OPEN_RE, _NAMESPACED_CLOSE_RE, _namespace, Quoted(text), nearest=True)]
                   + [(s, e, body.strip()) for s, e, body in
                      _blocks(text, _GEMMA_OPEN_RE, _GEMMA_CLOSE_RE, quoted=Quoted(text), nearest=True)]
                   + [(s, e, text[s:e]) for s, e, _ in
                      _blocks(text, _DSML_OPEN_RE, _DSML_CLOSE_RE, quoted=Quoted(text))])
    kept: list[tuple[int, int, str]] = []
    for envelope in found:
        if not kept or envelope[0] >= kept[-1][1]:
            kept.append(envelope)
    return kept


def parse_tool_calls_from_content(
    text: str,
    tools: list[dict[str, Any]],
    *, max_calls: int | None = None,
) -> tuple[str, list[dict[str, Any]] | None]:
    if not tools:
        return text, None
    known = {tool_spec_name(tool).lower(): tool_spec_name(tool) for tool in tools}
    schemas = parameter_schemas(tools)
    envelopes = _envelopes(text)
    if not envelopes:
        bare_calls = _parse_bare_json_tool_calls(text, known, max_calls=max_calls)
        if bare_calls is not None:
            return "", bare_calls
        return text, None
    calls: list[dict[str, Any]] = []
    residue_parts: list[str] = []
    cursor = 0
    for start, end, block in envelopes:
        residue_parts.append(text[cursor:start])
        cursor = end
        if max_calls is not None and len(calls) >= max_calls:
            continue
        try:
            dsml = _DSML_BLOCK_RE.fullmatch(block)
            if dsml is not None:
                parsed = _parse_dsml_calls(dsml.group(1))
            else:
                one = _parse_tool_call_payload(block, schemas, complete=max_calls is not None)
                parsed = None if one is None else [one]
        except (ValueError, TypeError):
            parsed = None
        if not parsed or any(name.lower() not in known for name, _ in parsed):
            # A malformed or unoffered call stays text: the reply is content, never an error or a client retry loop.
            if max_calls is None:
                residue_parts.append(text[start:end])
            continue
        for one in parsed:
            if max_calls is None or len(calls) < max_calls:
                calls.append(_openai_tool_call(*one, known))
    residue_parts.append(text[cursor:])
    content = "".join(residue_parts).strip()
    return content, calls or None


def stream_tool_call_deltas(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []
    for index, tool_call in enumerate(tool_calls):
        function = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(function, dict):
            continue
        deltas.append(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": str(tool_call.get("id") or f"call_{index}"),
                        "type": str(tool_call.get("type") or "function"),
                        "function": {
                            "name": str(function.get("name") or ""),
                            "arguments": "",
                        },
                    }
                ]
            }
        )
        arguments = str(function.get("arguments") or "")
        if arguments:
            deltas.append({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]})
    return deltas
