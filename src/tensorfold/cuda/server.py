"""OpenAI server for the CUDA engines: a family's ``cuda_engine`` gives ``eos``, ``generate`` and ``follow``."""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from tensorfold.engine import grammar
from tensorfold.server.cancellation import RequestCancelled
from tensorfold.server.errors import CONTEXT_LIMIT, RequestError, refusal
from tensorfold.server.messages import validate_modalities
from tensorfold.server.probabilities import (CompletionProbabilities, TokenBytes, completion_probability_options,
                                             probability_options)
from tensorfold.server.request_options import (_EFFORT_ORDER, heard_effort, parse_numbers, template_effort,
                                               thinking_fields)
from tensorfold.server.stopping import matched_stop, stop_options
from tensorfold.server.thinking_notes import unanswered
from tensorfold.server.token_routes import flag, token_ids
from tensorfold.server.tool_policy import ToolCallPolicy
from tensorfold.engine.call_gate import CallGate, PrefillOpen, ThinkBudget, ThinkCall, ThinkEnd, call_format, generate_gated
from tensorfold.engine import think_loop
from tensorfold.engine.think_guard import GuardConfig, ThinkGuard, decide, end_session
from tensorfold.engine.tool_draft import ToolCallStreamer
from tensorfold.server.tools import active_tool_specs, tool_choice_requires_call

from tensorfold.cuda import health
from tensorfold.cuda.chat_template import ChatTemplate
from tensorfold.cuda.prompt_ids import PromptIds
from tensorfold.cuda.reply_text import (StopStrings, StreamDecoder, close_call, cut_glm_call, hide_tool_calls, open_call,
                                        parse_tool_calls)
from tensorfold.cuda.turns import Turns, Yield
from tensorfold.server.text import (CALL_PROBE, THINK_MARKERS, call_opener, is_title_request, reasoning_count,
                                    split_thinking)
from tensorfold.vision.images import DEFAULT_LIMITS, ImageLimits


# -- requests --------------------------------------------------------------------------------

_MADE = threading.Lock()                # guards the lazily made per-app ``Turns``

_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed")
# cache_salt is kept only as its HMAC under this key (upstream TensorFold #3222): no kept state's key can be tested
# against a guessed salt, and the salt itself is never stored or logged. A new key at each start
_SALT_KEY = secrets.token_bytes(32)
SALT_BYTES = 1024
_CONTINUE_MARK = "\x00tensorfold-continue\x00"   # no template trims it, and no message holds it


@dataclass(slots=True)
class PreparedRequest:
    prompt: list[int]
    max_tokens: int
    tools: list[dict[str, Any]]
    thinking: bool
    sampling: Any          # the engine's ``Sampling``, or None for greedy decoding
    ignore_eos: bool = False
    stop: tuple[str, ...] = ()
    vision: Any = None
    grammar: Any = None     # (spec, compiled grammar) of the request's response_format, or None
    think_budget: int = 0   # reply tokens before the server closes a think block the reply leaves open (0: no limit)
    guard: GuardConfig | None = None   # the thinking guard as this request sets it (None: no guard)
    prefilled: bool = False  # the prompt ends in a thinking_prefill
    cache_salt: str | None = None   # the HMAC of the request's cache_salt: kept states are shared only within it
    # a text completion's echo, integer logprobs and prompt_logprobs, and the prompt's text an echo returns
    probabilities: CompletionProbabilities = field(default_factory=CompletionProbabilities)
    prompt_text: str = ""


_CALL_NAME = re.compile(r"<function=([^>\s]+)>|\"name\"\s*:\s*\"([^\"]+)\"")


def unparsed_calls(content: str) -> list[str]:
    """The name of each ``<tool_call>`` the parser left in ``content`` ("" when the text names none), in order."""

    names = []
    for piece in content.split("<tool_call>")[1:]:
        found = _CALL_NAME.search(piece.split("</tool_call>")[0])
        names.append((next((g for g in found.groups() if g), "") if found else "")[:64])   # model text: bounded
    return names


def _native_context(model_dir: Path) -> int:
    path = model_dir / "config.json"
    if not path.exists():
        return 0
    config = json.loads(path.read_text())
    text = config.get("text_config") or config
    limit = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    return int(limit) if isinstance(limit, int) and limit > 0 else 0


def loop_close(tok) -> tuple[list[int], list[int], int] | None:
    """The think-loop gate's close: (phrase and ``</think>``, the blank line a reply without a grammar adds,
    ``</think>``). None when TENSORFOLD_THINK_LOOP=0 or the model has no ``</think>``."""

    think_end = tok.token_to_id("</think>") if think_loop.enabled() else None
    if think_end is None:
        return None
    return ([*tok.encode(think_loop.CLOSE_TEXT, add_special_tokens=False).ids, think_end],
            tok.encode("\n\n", add_special_tokens=False).ids, think_end)


class App:
    """Serve one engine with sampling and reply-length defaults for requests that omit them."""

    reads_ignore_eos = False            # True where the engine reads ``ignore_eos`` itself; a ``stop_eos`` engine is given it
    think_guard: GuardConfig | None = None   # --thinking-guard: the decision model that may close a think block
    joint = None                        # a decision model's head (``tensorfold.server.joint_schema``)

    def __init__(self, engine, model_dir: Path, served: str, *, default_thinking: bool = False,
                 sampling: dict[str, Any] | None = None, max_tokens: int = 4096,
                 context_window: int | None = None, reasoning_effort: str | None = None, thinking_budget: int = 0,
                 answer_budget: int = 0, aliases: tuple[str, ...] | list[str] = (), vision_max_images: int | None = None,
                 vision_image_tokens: int | None = None,
                 background_ids: tuple[str, ...] | frozenset[str] = ()):
        from tokenizers import Tokenizer

        self.engine = engine
        self.vision = getattr(engine, "vision", None)
        self.image_limits = DEFAULT_LIMITS if vision_max_images is None and vision_image_tokens is None else \
            ImageLimits(**({} if vision_max_images is None else {"max_images": vision_max_images}),
                        **({} if vision_image_tokens is None else {"max_visual_tokens": vision_image_tokens}))
        self.served = served
        self.aliases = tuple(str(alias).strip() for alias in aliases if str(alias).strip())
        self.background_ids = frozenset(background_ids)   # --name-priority ID=background: a default for this id
        self.model_dir = Path(model_dir)
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.template = ChatTemplate(model_dir)
        self._call_probe()                           # rendered once here, so a request still renders once
        self.loop_close = loop_close(self.tok)       # tokenized once here, so a request still encodes once
        self.default_thinking = default_thinking
        self.reasoning_effort, self.thinking_budget = reasoning_effort, int(thinking_budget)   # the Mac's defaults
        self.sampling = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, **(sampling or {})}
        self.max_tokens = int(max_tokens)
        self.answer_budget = int(answer_budget)       # --answer-budget: thinking off and no max_tokens asked
        self.native_context_window = _native_context(model_dir)
        self.context_window = self.native_context_window if context_window is None else int(context_window)
        if self.context_window < 0:
            raise ValueError("context_window must be 0 or a positive token count")
        self.turns = Turns()                # one request at a time where the engine decodes one
        from tensorfold.server.joint_schema import JointSchema, has_head
        from tensorfold.server.label_readout import LabelReadout, has_readout

        def plain(text: str) -> list[int]:
            return [int(t) for t in self.tok.encode(text, add_special_tokens=False).ids]

        if has_head(self.model_dir):          # it answers /v1/decisions and /v1/systemone
            request = self._prompt_ids().request          # the state and questions encode as plain text
            self.joint = JointSchema.load(self.model_dir, engine, plain, request.ids if request is not None else None)
        elif has_readout(self.model_dir):     # the same routes, answered from label logits (PelaAI/KnowLine)
            ids = self._prompt_ids()
            self.joint = LabelReadout.load(
                self.model_dir, engine,
                lambda turns: self.template.render(turns, tools=None, enable_thinking=False, request=ids.request),
                ids.encode, plain)

    @property
    def model_ids(self) -> list[str]:
        """The ids this endpoint answers to, as the MLX server lists them: ``--name`` first, then each ``--alias``."""

        ids: list[str] = []
        for model_id in (self.served, *getattr(self, "aliases", ())):
            if model_id and model_id not in ids:
                ids.append(model_id)
        return ids

    def reasoning_info(self) -> dict[str, Any] | None:
        """``/v1/models``' OpenRouter-style ``reasoning`` for a model that thinks: the thinking default, the server's
        default effort, and the template's levels highest first, then none where thinking can go off (upstream
        TensorFold 1.0.12, #819). None for a model that does not think."""

        levels = getattr(self.template, "efforts", frozenset())
        switch = bool(getattr(self.template, "thinking_switch", False))
        if not (switch or levels or self.tok.token_to_id("</think>") is not None):
            return None
        info: dict[str, Any] = {"default_enabled": bool(self.default_thinking)}
        default = heard_effort(None, getattr(self, "reasoning_effort", None), levels)
        if default:
            info["default_effort"] = default
        if levels:
            info["supported_efforts"] = [e for e in _EFFORT_ORDER if e in levels] + (["none"] if switch else [])
        return info

    def max_model_len(self) -> int | None:
        """vLLM's ``max_model_len``, which ``/v1/models`` and ``/tokenize`` report: the prompt-plus-reply window this
        server admits, else the model's own, so a client can size its context without a probe. None when neither is
        known (no ``max_position_embeddings`` and no ``--context``)."""

        limit = self._context_limit()
        return limit if limit is not None else (self.native_context_window or None)

    def reply_model(self, body: Any) -> str:
        """The id a reply names: the one the request asked for when this endpoint answers to it, else ``--name``."""

        asked = body.get("model") if isinstance(body, dict) else None
        return asked if isinstance(asked, str) and asked in self.model_ids else self.served

    def _check_fields(self, body: dict[str, Any], chat: bool | None = None) -> str | None:
        import inspect

        if not isinstance(body, dict):
            return "the request body must be a JSON object"
        chat = "messages" in body if chat is None else chat
        try:
            if chat:
                probability_options(body, supported=bool(getattr(self.engine, "supports_logprobs", False)))
            self._completion_probabilities(body, chat)
        except RequestError as exc:
            return str(exc)
        if body.get("draft", True) is False and "draft" not in inspect.signature(self.engine.generate).parameters:
            return "this model's CUDA engine has no serial switch (\"draft\": false)"
        if not isinstance(body.get("messages", []), list):
            return "messages must be a list"
        problem = grammar.refusal(body)                 # a malformed grammar field, or one beside a required call
        if problem is None and grammar.request_spec(body) and "constraint" not in inspect.signature(
                self.engine.generate).parameters:
            problem = "this model's engine does not enforce structured output"
        if problem is None and grammar.request_spec(body) and getattr(self.engine, "refuses_structured_output", None):
            problem = self.engine.refuses_structured_output       # e.g. Flash Next on two ranks with --parallel
        return problem

    def _completion_probabilities(self, body: dict[str, Any], chat: bool) -> CompletionProbabilities:
        """A text completion's ``echo``, integer ``logprobs`` and ``prompt_logprobs``, refused where this engine cannot
        answer them. The prompt's rows need ``scores_prompts``: a fresh prefill that heads every prompt row."""

        asked = completion_probability_options(body, chat)
        if asked.top is not None and not getattr(self.engine, "supports_logprobs", False):
            raise RequestError("logprobs are not supported by this model or backend")
        if asked.prompt and not getattr(self.engine, "scores_prompts", False):
            raise RequestError(f"prompt logprobs (echo with logprobs, or prompt_logprobs) are not supported by this "
                               f"model's CUDA engine ({type(self.engine).__name__})")
        return asked

    def _cache_salt(self, body: dict[str, Any]) -> str | None:
        """The HMAC of the request's ``cache_salt``, or None without one. Kept prompt states are resumed only by
        requests with the same salt, and unsalted ones only by unsalted requests; salted states stay in memory, off
        the disk store (upstream TensorFold #3222, #4504). An engine that cannot keep them apart refuses the salt."""

        salt = body.get("cache_salt")
        if salt is None:
            return None
        if not isinstance(salt, str) or not salt or len(salt.encode()) > SALT_BYTES:
            raise RequestError(f"cache_salt must be a non-empty string of at most {SALT_BYTES} bytes")
        if not getattr(self.engine, "keeps_salts", False):
            raise RequestError(f"cache_salt: this model's CUDA engine ({type(self.engine).__name__}) cannot keep "
                               "prompt states apart by salt")
        return hmac.new(_SALT_KEY, salt.encode(), hashlib.sha256).hexdigest()

    def echo_text(self, body: dict[str, Any], prompt: list[int]) -> str:
        """The prompt an ``echo`` returns: a text prompt as sent, token ids as their text."""

        text = body.get("prompt")
        return text if isinstance(text, str) else self.tok.decode(prompt, skip_special_tokens=False)

    def _grammars(self) -> grammar.Grammars:
        return grammar.compiler(self, getattr(self, "model_dir", None), self.engine.eos)

    def _engine_capacity(self) -> int | None:
        capacities = []
        for name in ("context_window", "limit"):
            limit = getattr(self.engine, name, None)
            if isinstance(limit, int):
                capacities.append(max(0, limit))
        return min(capacities) if capacities else None

    def _restart(self, need: int, ranks: str = "") -> str:
        """A larger ``--context`` to restart with, only where the startup admission would accept it."""

        largest = (getattr(self.engine, "capacity_plan", None) or {}).get("largest_window")
        if largest is None or need > largest:
            return ""
        return f", or restart{ranks} with --context {need} or more (this memory admits up to {largest})"

    def _context_limit(self) -> int | None:
        limits = [self.context_window] if self.context_window > 0 else []
        capacity = self._engine_capacity()
        if capacity is not None:
            limits.append(capacity)
        return min(limits) if limits else None

    @property
    def effective_context_window(self) -> int | None:
        """Safe prompt-plus-reply capacity; None is unlimited, while zero refuses every prompt."""

        return self._context_limit()

    def decisions(self, body: dict[str, Any]) -> dict[str, Any]:
        """Answer typed questions from next-token label logits. No text is generated."""

        from jinja2.exceptions import TemplateError

        from tensorfold.server.decisions import DecisionError, build_response, prompts_for

        if self.joint is not None:
            return self._joint(self.joint.decisions, body)
        if not hasattr(self.engine, "score_labels"):
            raise RequestError("this model's CUDA engine does not score decision labels")

        def render(content: str) -> str:
            try:
                return self.template.render([{"role": "user", "content": content}], tools=None, enable_thinking=False,
                                            request=self._prompt_ids().request)
            except TemplateError as exc:
                raise DecisionError(f"the chat template failed: {exc}") from exc

        try:
            prepared = prompts_for(body, render, self._prompt_ids().encode, context_len=self.effective_context_window)
        except DecisionError as exc:
            raise RequestError(str(exc)) from exc
        turns = self._turns()
        turns.take(False)
        try:
            many = getattr(self.engine, "score_labels_many", None)
            if many is not None and len(prepared) > 1:   # the questions' prompts fill together
                try:
                    scored = many([(item.prompt_ids, item.label_ids) for item in prepared])
                except ValueError as exc:
                    raise RequestError(f"questions: {exc}") from exc
                return build_response(body, prepared, scored)
            scored = []
            for item in prepared:
                try:
                    scored.append(self.engine.score_labels(item.prompt_ids, item.label_ids))
                except ValueError as exc:
                    raise RequestError(f"question {item.id!r}: {exc}") from exc
            return build_response(body, prepared, scored)
        finally:
            turns.give()

    def systemone(self, body: dict[str, Any]) -> dict[str, Any]:
        """A Jev/SystemOne request body, answered by a decision model's joint schema head."""

        if self.joint is None:
            raise RequestError("/v1/systemone needs a decision model: a joint schema head (Cloudflare/clef) or label logits (PelaAI/KnowLine)")
        return self._joint(self.joint.systemone, body)

    def _joint(self, answer: Callable[[dict[str, Any]], dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
        turns = self._turns()
        turns.take(False)
        try:
            return answer(body)
        except ValueError as exc:            # DecisionError, or an engine refusal (a prompt past the capacity)
            raise RequestError(str(exc)) from exc
        finally:
            turns.give()

    def _requested_tokens(self, body: dict[str, Any]) -> int:
        for name in ("max_tokens", "max_completion_tokens"):
            value = body.get(name)
            if value is not None:
                try:
                    int(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RequestError(f"{name} must be an integer token count") from exc
        return max(1, int(body.get("max_tokens") or body.get("max_completion_tokens") or self.max_tokens))

    def _thinking_prefill(self, body: dict[str, Any], thinking: bool) -> str:
        """The request's ``thinking_prefill``: text the reply's think block starts with, as if the model wrote it, so
        it reasons in the shape the text opens (tf-runs/gpu-1105: Pólya's four steps 66/80 with it, 21/91 without).
        The reply's reasoning is the model's text after it. "" when absent."""

        prefill = body.get("thinking_prefill")
        if prefill is None or prefill == "":
            return ""
        if not isinstance(prefill, str):
            raise RequestError("thinking_prefill must be a string")
        if not thinking:
            raise RequestError("thinking_prefill needs thinking on, without continue_final_message")
        if any(spelling in prefill for spelling in {*self._prompt_ids().ids, "<think>", THINK_MARKERS[1]}):
            raise RequestError("thinking_prefill must not hold a special token such as </think>")
        return prefill

    def _guard(self, body: dict[str, Any], thinking: bool) -> GuardConfig | None:
        """The thinking guard as the request sets it: ``thinking_guard`` false turns it off, an object sets its
        ``threshold`` or ``gap``, and absent takes ``--thinking-guard``'s; None without a guard or with the think
        block closed."""

        asked = body.get("thinking_guard")
        if asked is None or asked is True:
            asked = {}
        if asked is False:
            return None
        if not isinstance(asked, dict) or set(asked) - {"threshold", "gap"}:
            raise RequestError("thinking_guard must be false, true, or an object of threshold and gap")
        threshold = asked.get("threshold")
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                      or not 0 < threshold <= 1):
            raise RequestError("thinking_guard threshold must be above 0 and at most 1")
        gap = asked.get("gap")
        if gap is not None and (isinstance(gap, bool) or not isinstance(gap, int) or gap < 0):
            raise RequestError("thinking_guard gap must be a whole number of 0 or more")
        if self.think_guard is None:
            if asked:
                raise RequestError("thinking_guard needs a server started with --thinking-guard")
            return None
        if not thinking or self.tok.token_to_id("</think>") is None:
            return None
        return replace(self.think_guard, **{k: v for k, v in asked.items() if v is not None})

    def _prepare(self, body: dict[str, Any], chat: bool) -> PreparedRequest:
        from jinja2.exceptions import TemplateError

        validate_modalities(body)
        ToolCallPolicy(body)
        ignore_eos, stop = stop_options(body)
        salt = self._cache_salt(body)
        asked = self._completion_probabilities(body, chat)
        max_tokens = self._requested_tokens(body)
        try:
            tools = active_tool_specs(body.get("tools"), body.get("tool_choice"))
        except ValueError as exc:
            raise RequestError(str(exc)) from None
        kwargs = body.get("chat_template_kwargs")
        if kwargs is None:                   # absent or null: the server's defaults
            kwargs = {}
        elif not isinstance(kwargs, dict):   # [], "", false and 0 included
            raise RequestError("chat_template_kwargs must be a JSON object or null")
        kwargs = dict(kwargs)
        # reasoning_effort and enable_thinking as the Mac server reads them: the template hears an effort when thinking,
        # and with thinking off only one the request or the server named (template_effort)
        levels = getattr(self.template, "efforts", frozenset())
        fields = thinking_fields(body, levels)
        kwargs.pop("enable_thinking", None)
        kwargs.pop("reasoning_effort", None)
        thinking = bool(fields.get("enable_thinking", self.default_thinking))
        if not thinking and body.get("max_tokens") is None and body.get("max_completion_tokens") is None:
            # GLM-5.3 with thinking off reasons in its answer on 3 of 176 coding replies and ran to the 98k window
            # (tf-runs/bench3, 19 Oct), where its longest finished reply was 18,279 tokens
            max_tokens = min(max_tokens, getattr(self, "answer_budget", 0) or max_tokens)
        effort = heard_effort(fields.get("reasoning_effort"), getattr(self, "reasoning_effort", None), levels)
        if template_effort(effort, thinking):
            kwargs["reasoning_effort"] = effort
        budget = parse_numbers({"thinking_budget": body.get("thinking_budget")})["thinking_budget"]
        budget = int(budget or getattr(self, "thinking_budget", 0)) if chat and thinking else 0     # 0: the default
        spec = grammar.request_spec(body)
        top = probability_options(body, supported=bool(getattr(self.engine, "supports_logprobs", False))) \
            if chat else None
        if top is not None:
            if not chat or body.get("stream") or thinking or tools or stop or spec is not None or budget:
                raise RequestError("logprobs support nonstreamed text chat with thinking off, without tools, "
                                   "stop strings or structured output")
        if asked.echo or asked.top is not None or asked.prompt:
            if body.get("stream") or stop or spec is not None:
                raise RequestError("echo, logprobs and prompt_logprobs on /v1/completions support unstreamed "
                                   "completions without stop strings or structured output")
        if (top is not None or asked.top is not None or asked.prompt) and not hasattr(self, "_probability_decoder"):
            self._probability_decoder = TokenBytes(self.tok)
        compiled = (spec, self._grammars().compile(spec)) if spec is not None else None
        prefill = ""
        if chat:
            if not isinstance(body.get("messages"), list):
                raise RequestError("messages must be a list")
            from tensorfold.server.prompts import has_images, prepare_images

            continued = body.get("continue_final_message") is True
            if continued:
                last = body["messages"][-1] if body["messages"] else None
                if not (isinstance(last, dict) and last.get("role") == "assistant"
                        and isinstance(last.get("content") or "", str)):
                    raise RequestError("continue_final_message needs a final assistant message with text content")
            prefill = self._thinking_prefill(body, thinking and not continued)

            def render(messages: list[dict[str, Any]], **images: bool) -> str:   # text renders as it always has
                extra = kwargs
                if continued:   # the turn renders closed; a marker after its text finds where to cut it open again
                    messages = [*messages[:-1], {**messages[-1], "content": (messages[-1].get("content") or "")
                                                 + _CONTINUE_MARK}]
                    extra = {**kwargs, "add_generation_prompt": False}
                try:
                    text = self.template.render(messages, tools=tools, enable_thinking=thinking, extra=extra,
                                                request=self._prompt_ids().request, **images)
                except TemplateError as exc:     # the checkpoint's template refuses the request (``raise_exception``)
                    raise RequestError(f"the chat template rejected the request: {exc}") from exc
                if continued:
                    cut = text.rfind(_CONTINUE_MARK)
                    if cut < 0:
                        raise RequestError("continue_final_message: the chat template did not render the final "
                                           "assistant message's content")
                    text = text[:cut]
                return text

            def answering(text: str) -> bool:
                """Whether the reply is answer text: thinking is on but the continued turn closed its think block.
                The rendered text escapes the request's own spellings, so a quoted tag in the reasoning closes nothing."""

                return continued and text.rfind(THINK_MARKERS[1]) > text.rfind("<think>")

            if has_images(body["messages"]):
                if prefill:
                    raise RequestError("thinking_prefill supports text chat only, without images")
                shown: list[str] = []            # the text the frontend expands, its escapes in place

                def render_images(messages: list[dict[str, Any]]) -> str:
                    shown.append(render(messages, allow_images=True))
                    return shown[-1]

                rendered = prepare_images(self.vision, body["messages"], render_images,
                                          context_limit=self._context_limit(),
                                          limits=getattr(self, "image_limits", DEFAULT_LIMITS),
                                          encode=self._prompt_ids().encode)
                thinking = thinking and not answering(shown[-1] if shown else "")
                budget = budget if thinking else 0
                return PreparedRequest(rendered.tokens, max_tokens, tools, thinking,
                                       self.sampling_for(body, rendered.tokens), ignore_eos=ignore_eos, stop=stop,
                                       vision=rendered.vision, grammar=compiled, think_budget=budget,
                                       guard=self._guard(body, thinking), cache_salt=salt)
            text = render(body["messages"])
            prompt = self._prompt_ids().encode(text)
            thinking = thinking and not answering(text)
            budget = budget if thinking else 0
            if prefill:
                if text.rfind("<think>") <= text.rfind(THINK_MARKERS[1]):
                    raise RequestError("thinking_prefill: the chat template's prompt does not open a think block")
                # its own ids after the prompt's, as tf-runs/gpu-1105 measured it (a joined text can merge "\n##")
                prompt += self.tok.encode(prefill, add_special_tokens=False).ids
        elif isinstance(body.get("prompt"), list):       # token ids (vLLM's and OpenAI's form): served as given
            prompt = self.token_ids(body["prompt"])
        else:
            text = body.get("prompt")
            if not isinstance(text, str):
                raise RequestError("prompt must be a string or a list of token ids")
            prompt = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", False)).ids
        if not prompt:
            raise RequestError("rendered prompt is empty")
        # sampling is resolved here, so a malformed control is refused before a stream opens
        return PreparedRequest(prompt, max_tokens, tools, thinking, self.sampling_for(body, prompt),
                               ignore_eos=ignore_eos, stop=stop, grammar=compiled, think_budget=budget,
                               guard=self._guard(body, chat and thinking), prefilled=bool(prefill), cache_salt=salt,
                               probabilities=asked, prompt_text=self.echo_text(body, prompt) if asked.echo else "")

    def token_ids(self, value: Any, field: str = "prompt") -> list[int]:
        """Token ids as a request gives them (a list, or a list holding one list); RequestError outside the
        vocabulary."""

        size = getattr(self.tok, "get_vocab_size", None)
        return token_ids(value, size(with_added_tokens=True) if size is not None else None, field)

    def tokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """vLLM's ``/tokenize`` (``server.token_routes``): a prompt's ids (``add_special_tokens``, default true, as
        vLLM's), or ``messages``' as the chat route renders them (``add_generation_prompt``, default true)."""

        if not isinstance(body, dict):
            raise RequestError("the request body must be a JSON object")
        strings = flag(body, "return_token_strs", False)
        if "messages" in body:
            fields = dict(body)
            if "add_generation_prompt" in body:
                kwargs = body.get("chat_template_kwargs")
                kwargs = {} if kwargs is None else kwargs
                if not isinstance(kwargs, dict):
                    raise RequestError("chat_template_kwargs must be a JSON object or null")
                fields["chat_template_kwargs"] = {**kwargs,
                                                  "add_generation_prompt": flag(body, "add_generation_prompt", True)}
            ids = self._prepare(fields, True).prompt
        else:
            text = body.get("prompt")
            if not isinstance(text, str):
                raise RequestError("prompt must be a string (or send messages)")
            ids = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", True)).ids
        reply: dict[str, Any] = {"count": len(ids), "tokens": [int(t) for t in ids], "max_model_len": self.max_model_len()}
        if strings:
            reply["token_strs"] = [self.tok.id_to_token(t) for t in reply["tokens"]]
        return reply

    def detokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """vLLM's ``/detokenize``: the text of ``tokens``, special tokens included."""

        if not isinstance(body, dict):
            raise RequestError("the request body must be a JSON object")
        return {"prompt": self.tok.decode(self.token_ids(body.get("tokens"), "tokens"), skip_special_tokens=False)}

    def check(self, body: dict[str, Any], *, prepared: PreparedRequest | None = None,
              chat: bool | None = None) -> str | None:
        """Why the request cannot run, or None; rendered before a stream's headers are sent."""

        chat = isinstance(body, dict) and "messages" in body if chat is None else chat
        problem = self._check_fields(body, chat)
        if problem:
            return problem
        if prepared is None:
            try:
                prepared = self._prepare(body, chat)
            except RequestError as exc:
                return str(exc)
        limit = self._context_limit()
        if limit is not None and len(prepared.prompt) >= limit:
            kind = "safe cache capacity" if limit == self._engine_capacity() else "context window"
            native = f" (model window: {self.native_context_window} tokens)" if self.native_context_window else ""
            return (f"{CONTEXT_LIMIT} {limit} tokens: the rendered prompt has {len(prepared.prompt)} tokens and leaves "
                    f"no room for a reply in the server's {limit}-token {kind}{native}, which exceeds the context "
                    f"window; shorten the prompt"
                    f"{self._restart(len(prepared.prompt) + 1)}")
        asked = body.get("max_tokens") or body.get("max_completion_tokens")
        if limit is not None and asked and len(prepared.prompt) + prepared.max_tokens > limit:
            kind = "safe cache capacity" if limit == self._engine_capacity() else "context window"
            return (f"{CONTEXT_LIMIT} {limit} tokens: the rendered prompt has {len(prepared.prompt)} tokens and "
                    f"requests {prepared.max_tokens} reply tokens, which exceeds the context window (the server's "
                    f"{limit}-token {kind}); reduce the prompt or reply length"
                    f"{self._restart(len(prepared.prompt) + prepared.max_tokens)}")
        return None

    def prepare(self, body: dict[str, Any], chat: bool) -> PreparedRequest:
        problem = self._check_fields(body, chat)
        if problem:
            raise refusal(problem)
        prepared = self._prepare(body, chat)
        problem = self.check(body, prepared=prepared, chat=chat)
        if problem:
            raise refusal(problem)
        limit = self._context_limit()
        if limit is not None:
            prepared.max_tokens = min(prepared.max_tokens, limit - len(prepared.prompt))
        return prepared

    def sampling_for(self, body: dict[str, Any], prompt: list[int]):
        """Keyed sampling (the seed, else one drawn from the prompt), or None for greedy; RequestError if malformed."""

        from tensorfold.engine.exact_sampling import Sampling, seed_for

        fields = parse_numbers({k: body[k] for k in _SAMPLING_FIELDS if body.get(k) is not None})
        temp = float(fields.get("temperature", self.sampling["temperature"]))
        if temp <= 0:
            return None
        seed = fields.get("seed")
        top_k = fields.get("top_k", self.sampling["top_k"])
        top_p = fields.get("top_p", self.sampling["top_p"])
        min_p = fields.get("min_p", self.sampling.get("min_p", 0.0))
        return Sampling(int(seed) if seed is not None else seed_for(prompt), temp, int(top_k), float(top_p),
                        float(min_p))

    def run(self, body: dict[str, Any], chat: bool, emit: Callable[[dict[str, Any]], bool], *,
            prepared: PreparedRequest | None = None, cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        """One reply; once ``cancelled()`` holds, a waiting request raises ``RequestCancelled`` unstarted, a running one stops at its next round and raises it after ``generate``."""

        arrived = time.perf_counter()
        prepared = prepared if prepared is not None else self.prepare(body, chat)
        prompt, max_tokens = prepared.prompt, prepared.max_tokens
        tools, thinking = prepared.tools, prepared.thinking
        policy = ToolCallPolicy(body)
        sampling = prepared.sampling
        # end tokens end the reply and stay out of its text, unless it asks ignore_eos of an engine that reads it
        takes_stop_eos = "stop_eos" in inspect.signature(self.engine.generate).parameters
        ends = () if prepared.ignore_eos and (self.reads_ignore_eos or takes_stop_eos) else tuple(self.engine.eos)
        stops = StopStrings(prepared.stop, self.tok, ends)
        out: list[int] = []
        sent = {"reasoning": 0, "content": 0}
        stopped = {"client": False, "stop": False}
        failed: list[Exception] = []
        stream = StreamDecoder(self.tok, ends, self.tok.token_to_id("</think>") if chat and thinking else None)
        # calls stream as argument deltas while written (as on the Mac); one-call requests keep the end parser
        calls_stream = ToolCallStreamer(tools) if tools and not policy.single else None
        answer_raw = [""]
        # the template's calls hide at once; a one-call request filters with ToolCallPolicy instead
        own_opener = self._call_opener() if tools and not policy.single else None

        def accept(envelope: str) -> bool:     # a one-call request's envelope: shown as text unless it is the call
            return parse_tool_calls(envelope, tools, max_calls=1)[1] is not None

        def visible(finished: bool) -> tuple[str, str]:
            raw = stream.final() if finished else stream.text
            # stop strings match the generated text, reasoning included, before it is split (as on the Mac)
            raw = stops.visible(raw, partial=not finished) if stops.strings else raw
            if chat and thinking:
                reasoning, answer = split_thinking(raw, finished=finished, close_at=stream.close_at)
                if loop is not None and loop.fired:      # the loop close's phrase is the model's, not the client's
                    reasoning = think_loop.hide(reasoning, finished=finished)
            else:
                reasoning, answer = "", raw
            answer_raw[0] = answer
            if tools:
                shown = (policy.content(answer, finished=finished, accept=accept) if policy.single
                         else hide_tool_calls(answer, finished=finished, opener=own_opener))
                # while streaming, text after a hidden envelope waits for the end: only the final parse knows whether
                # the envelope was a call or stays in the content, as an unoffered call's does (upstream #1365)
                answer = shown if finished or policy.single else os.path.commonprefix([answer, shown])
            return reasoning, answer

        serving: list[Any] = [None]

        def on_tokens(new: list[int]) -> bool:
            # True stops the engine after this round; engines that finish on both ranks keep calling and get True
            if stopped["client"] or stopped["stop"] or failed:
                return True
            try:
                if stops.strings:
                    kept = []
                    for token in new:             # token by token: the round's width cannot move the cut
                        kept.append(token)
                        out.append(token)
                        if stops.hit(out):
                            stopped["stop"] = True
                            break
                    new = kept
                else:
                    out.extend(new)
                stream.add(new)
                reasoning, answer = visible(False)
                delta: dict[str, Any] = {}
                if len(reasoning) > sent["reasoning"]:
                    delta["reasoning_content"] = reasoning[sent["reasoning"]:]
                    sent["reasoning"] = len(reasoning)
                if len(answer) > sent["content"]:
                    delta["content"] = answer[sent["content"]:]
                    sent["content"] = len(answer)
                if delta and not emit(delta):
                    stopped["client"] = True
                if calls_stream is not None and not stopped["client"]:
                    for call_delta in calls_stream.feed(answer_raw[0]):   # never the reasoning
                        if not emit(call_delta):
                            stopped["client"] = True
                            break
                if not stopped["client"] and cancelled is not None and cancelled():   # every round, text or not
                    stopped["client"] = True
                if serving[0] is not None:
                    serving[0].saw()
            except Exception as exc:        # noqa: BLE001  raised after generate returns, never into the engine
                failed.append(exc)
                return True
            return stopped["client"] or stopped["stop"]

        draft = body.get("draft", True) is not False
        gate = self._call_gate(prompt, tools) if tools and tool_choice_requires_call(body.get("tool_choice")) else None

        from tensorfold.engine.probabilities import Probabilities, PromptProbabilities

        asked = prepared.probabilities
        probabilities = None
        if chat and body.get("logprobs"):
            probabilities = Probabilities(body.get("top_logprobs") or 0, len(prompt), max_tokens)
        elif asked.prompt:              # every prompt row is scored by a fresh prefill: no kept state, no drafts
            probabilities, draft = PromptProbabilities(asked.width, len(prompt), max_tokens), False
        elif asked.top is not None:
            probabilities = Probabilities(asked.width, len(prompt), max_tokens)
        options: dict[str, Any] = {} if draft else {"draft": False}
        if probabilities is not None:
            options["probabilities"] = probabilities
        if prepared.cache_salt is not None:
            options["cache_salt"] = prepared.cache_salt
        if takes_stop_eos:
            options["stop_eos"] = not prepared.ignore_eos
        shaped = prepared.grammar is not None or prepared.think_budget > 0
        think_end = self.tok.token_to_id("</think>") if chat and thinking and shaped else None
        budget = self._think_budget(prepared, think_end)
        # background: the request's own priority, else --name-priority's default for its id; title requests always
        by_name = "priority" not in body and self.reply_model(body) in getattr(self, "background_ids", ())
        title = chat and is_title_request(body.get("messages"), tools)
        background = body.get("priority") == "background" or by_name or title
        concurrent = getattr(self.engine, "concurrent", False)
        turns = None if concurrent else self._turns()
        if concurrent and background and "background" in inspect.signature(self.engine.generate).parameters:
            options["background"] = True            # the engine's scheduler orders its lanes and prompts
        transient = body.get("transient", title)
        if not isinstance(transient, bool):
            raise RequestError("transient must be true or false")
        # a one-off (a tool's extraction call, a session title by default) keeps no prompt state; an engine without
        # kept slots ignores it
        if concurrent and transient and "transient" in inspect.signature(self.engine.generate).parameters:
            options["transient"] = True
        # one engine at a time: a background reply yields between rounds (not on two ranks, which decode to the end)
        yielding = background and turns is not None and getattr(self.engine, "tp", 1) == 1
        guard = self._thinking_guard(prepared, body)
        loop = self._think_loop(prepared, chat and thinking)
        closing = self._think_end(prepared, ends, chat and thinking)
        opening = self._prefill_open(prepared, chat and thinking)
        moving = self._think_call(prepared, chat and thinking and bool(tools))
        gates = [g for g in (gate, budget, guard, loop, closing, opening, moving, Yield(turns) if yielding else None) if g is not None]

        cached: list[int] = []              # the prompt tokens the first run found cached (usage's cached_tokens)

        def generate(ids: list[int], count: int, feed: Callable[[list[int]], bool], splice: Any = None) -> Any:
            if yielding and cached:                 # a run after a cut: foreground requests waiting go first
                turns.give()
                turns.take(True, cancelled)
            extra = dict(options)
            if prepared.grammar is not None:    # response_format: a fresh grammar state, after </think> when thinking
                spec, compiled = prepared.grammar
                # a run after the thinking budget's close (it ends at </think> under a grammar) starts in the grammar
                end = None if think_end is None or think_end in ids[len(prompt):] else think_end
                extra["constraint"] = self._grammars().constraint(compiled, think_end=end, spec=spec)
            if prepared.vision is not None:          # a gate's continuation keeps the images, positions extended
                from tensorfold.vision.qwen_processing import continued

                same = list(ids) == list(prepared.vision.token_ids)
                extra["vision"] = prepared.vision if same else continued(prepared.vision, ids,
                                                                       self.vision.frontend.config)
            if splice is not None:
                extra["splice"] = splice
            stats = self.engine.generate(ids, count, sampling, feed, **extra)
            if not cached:
                cached.append(int((stats or {}).get("cached") or 0))
            return stats

        # drafted text on an engine that can: a gate's fix goes into the live stream, and no reply is prefilled again
        inline = generate if (getattr(self.engine, "splices", False) and draft and not background
                              and prepared.grammar is None and probabilities is None) else None
        # an engine that decodes concurrent requests together (``concurrent``) takes them as they come
        if turns is not None:
            turns.take(background, cancelled)
        try:
            if cancelled is not None and cancelled():                # the client left while this request waited
                raise RequestCancelled("the client left before the request started")
            with health.of(self).running(len(prompt), out, arrived) as request:  # /health reads ``out``; rounds never call in
                serving[0] = request
                try:
                    stats = request.stats = generate_gated(generate, prompt, max_tokens, gates, on_tokens, inline)
                finally:
                    serving[0] = None
        finally:
            if turns is not None:
                turns.give()
        if failed:
            raise failed[0]
        if stopped["client"]:                                        # as the Mac server: nothing more is written
            raise RequestCancelled("the client left during the reply")
        stats = {**(stats or {}), "token_sha": token_sha(out)}
        if guard is not None:                         # its checks, and the paragraph its yes closed the block after
            stats["thinking_guard"] = guard.finish()
        if loop is not None and loop.record:          # the arm that closed a looping block, and where
            stats["think_loop"] = loop.record
        if closing is not None and closing.fired:     # the end token came inside the think block: closed instead
            stats["think_end_closed"] = True
            print("[tensorfold] an end token inside the think block: closed the block, the answer follows", flush=True)
        if opening is not None and opening.fired:     # </think> straight after the prefill: a blank line instead
            stats["prefill_kept_open"] = True
            print("[tensorfold] </think> right after the thinking prefill: a blank line instead, the thinking goes on",
                  flush=True)
        if moving is not None and moving.fired:       # a call opened inside the think block: closed, the call follows
            stats["think_call_moved"] = True
            print("[tensorfold] a tool call inside the think block: closed the block, the call follows", flush=True)
        reasoning, answer = visible(True)
        final: dict[str, Any] = {}
        if len(reasoning) > sent["reasoning"]:
            final["reasoning_content"] = reasoning[sent["reasoning"]:]
        raw_text = self.tok.decode([t for t in out if t not in ends], skip_special_tokens=False)
        text = stops.visible(raw_text)
        if tools and out and out[-1] in ends and not stopped["stop"]:   # the end token came inside a call: close it
            text += close_call(text, tools)
        raw_answer = split_thinking(text, finished=True, close_at=stream.close_at)[1] if chat and thinking else text
        content, calls = parse_tool_calls(raw_answer, tools, max_calls=policy.max_calls) if tools else (answer, None)
        if tools and policy.single:      # the stream's filter over the same text, so rejected envelopes stay
            content = policy.content(raw_answer, accept=accept).strip()
        cut = None
        if tools and calls_stream is not None and not stopped["stop"] and not (out and out[-1] in ends):
            cut = cut_calls(raw_answer, tools, calls_stream, policy.max_calls)     # max_tokens ended it in a call
        if cut is not None:
            content, calls, cut_streamed, deltas = cut
            for delta in deltas:
                emit(delta)
        streamed_text = answer[:sent["content"]]            # the final parse strips the whitespace the stream led with
        tail = (content[len(streamed_text):] if content.startswith(streamed_text) else
                content[len(streamed_text.lstrip()):] if content.startswith(streamed_text.lstrip()) else "")
        if tail:
            final["content"] = tail
        ended = "stop" if stopped["stop"] or (out and out[-1] in ends) else "length"
        # calls finish "tool_calls" only in a reply that ended on its own: one max_tokens ended may have gone on, so it
        # keeps "length", and the tensorfold block names the calls whose envelopes closed (upstream #4830)
        finish = "tool_calls" if calls and ended == "stop" else ended
        if calls and finish == "length":
            stats = {**(stats or {}), "complete_tool_calls": list(range(len(calls) - (cut is not None)))}
        warning = unanswered(finish, chat and thinking, content, calls)
        unparsed = unparsed_calls(content)
        if unparsed:          # a call the parser left as text (an undeclared name, or no tools): the client can tell
            stats = {**(stats or {}), "unparsed_tool_calls": unparsed}
            print(f"[tensorfold] the answer holds {len(unparsed)} tool call(s) left as text: {unparsed}", flush=True)
        if warning:
            print(warning, flush=True)
        print_done(len(prompt), (cached or [0])[0], thinking, out, finish, stats, request)
        if body.get("return_token_ids"):              # the reply's ids in the "tensorfold" block, for exactness checks
            stats = {**(stats or {}), "token_ids": [int(t) for t in out]}
        logprobs, completion = None, {}
        if chat and probabilities is not None:
            logprobs = self._probability_decoder.format(probabilities.emitted(out), ends)
        elif not chat:
            completion = self._completion_logprobs(prompt, out, ends, asked, probabilities, prepared.prompt_text)
        # the calls already sent as deltas; the handler sends the rest (a call the streamer could not follow)
        streamed = (cut_streamed if cut is not None
                    else calls_stream.index + 1 if calls_stream is not None and calls_stream.streamed else 0)
        return {"final": final, "calls": calls, "finish": finish, "content": content, "reasoning": reasoning,
                "stop_sequence": matched_stop(raw_text, stops.strings),
                **({"logprobs": logprobs} if logprobs is not None else {}), **completion,
                "prompt_tokens": len(prompt), "completion_tokens": len(out), "cached_tokens": (cached or [0])[0],
                "reasoning_tokens": reasoning_count(out, self.tok.token_to_id("</think>") if chat and thinking else None),
                "stats": stats, "calls_streamed": streamed}

    def _completion_logprobs(self, prompt: list[int], out: list[int], ends: tuple[int, ...],
                             asked: CompletionProbabilities, probabilities: Any, prompt_text: str) -> dict[str, Any]:
        """A text completion's ``echo_text``, legacy ``logprobs`` and vLLM ``prompt_logprobs``, as asked."""

        reply: dict[str, Any] = {}
        if asked.echo:
            reply["echo_text"] = prompt_text
        if probabilities is None:
            return reply
        decoder = self._probability_decoder
        prompt_rows = probabilities.prompt_rows(prompt) if asked.prompt else []
        if asked.top is not None:
            reply["logprobs"] = decoder.legacy(prompt if asked.echo else None, prompt_rows if asked.echo else [],
                                               probabilities.emitted(out), asked.top, 0, ends)
        if asked.prompt_top is not None:
            reply["prompt_logprobs"] = decoder.prompt_logprobs(prompt, prompt_rows, asked.prompt_top)
        return reply

    def persist(self) -> dict[str, Any]:
        """Write every kept prompt state not on disk yet and answer once they are (``POST /internal/persist``, which
        swap.py sends before it stops this server); at once when the engine keeps its states in memory only."""

        disk = getattr(self.engine, "disk", None)
        if disk is None:
            return {"disk": False, "written": 0}
        started = time.perf_counter()
        turns = None if getattr(self.engine, "concurrent", False) else self._turns()
        if turns is not None:                       # after the request under way, before a waiting background one
            turns.take(False)
        try:
            written = self.engine.persist(lambda: False)
        finally:
            if turns is not None:
                turns.give()
        return {"disk": True, "written": int(written), "states": len(disk.entries),
                "seconds": round(time.perf_counter() - started, 3)}

    def _prompt_ids(self) -> PromptIds:
        """The rendered prompts' pieces kept between requests (``prompt_ids``), made on first use."""

        with _MADE:
            return self.__dict__.setdefault("prompt_ids", PromptIds(self.tok))

    def _turns(self) -> Turns:
        """The engine's turns (one request at a time, background ones last), made on first use."""

        with _MADE:
            return self.__dict__.setdefault("turns", Turns())

    def _think_budget(self, prepared: PreparedRequest, think_end: int | None) -> ThinkBudget | None:
        """The Mac's thinking budget: the cut becomes ``_think_close``."""

        if prepared.think_budget <= 0 or think_end is None:
            return None
        return ThinkBudget(prepared.think_budget, self._think_close(prepared, think_end), think_end)

    def _think_end(self, prepared: PreparedRequest, ends: tuple[int, ...], thinking: bool) -> ThinkEnd | None:
        """The gate that turns an end token inside the think block into ``_think_close``; None with thinking off, or
        when the request ignores end tokens (``ignore_eos`` asks for the raw reply)."""

        think_end = self.tok.token_to_id("</think>") if thinking else None
        if think_end is None or not ends or prepared.ignore_eos:
            return None
        return ThinkEnd(ends, self._think_close(prepared, think_end), think_end)

    def _prefill_open(self, prepared: PreparedRequest, thinking: bool) -> PrefillOpen | None:
        """The gate that turns a ``</think>`` sampled straight after a thinking prefill into a blank line."""

        think_end = self.tok.token_to_id("</think>") if thinking and prepared.prefilled else None
        if think_end is None:
            return None
        return PrefillOpen(think_end, self.tok.encode("\n\n", add_special_tokens=False).ids)

    def _think_call(self, prepared: PreparedRequest, thinking: bool) -> ThinkCall | None:
        """The gate that moves a tool call opened inside the think block into the answer, or None (thinking off, no
        tools, or a tokenizer without a ``<tool_call>`` token)."""

        think_end = self.tok.token_to_id("</think>") if thinking else None
        opener = self.tok.token_to_id("<tool_call>") if think_end is not None else None
        if opener is None:
            return None
        decode = lambda ids: self.tok.decode(ids, skip_special_tokens=False)
        return ThinkCall(opener, self._think_close(prepared, think_end), think_end, decode=decode)

    def _think_close(self, prepared: PreparedRequest, think_end: int) -> list[int]:
        """A newline, </think> and a blank line (</think> alone under a grammar, which starts after it)."""

        close = [*self.tok.encode("\n", add_special_tokens=False).ids, think_end]
        if prepared.grammar is None:
            close += self.tok.encode("\n\n", add_special_tokens=False).ids
        return close

    def _think_loop(self, prepared: PreparedRequest, thinking: bool) -> think_loop.LoopGate | None:
        """The gate that closes a looping think block with a hidden phrase (TENSORFOLD_THINK_LOOP=0: None)."""

        made = getattr(self, "loop_close", None)
        if not thinking or made is None:
            return None
        close, blank, think_end = made
        return think_loop.LoopGate([*close, *(blank if prepared.grammar is None else [])], think_end,
                                   log=lambda line: print(line, flush=True))

    def _thinking_guard(self, prepared: PreparedRequest, body: dict[str, Any]) -> ThinkGuard | None:
        """The gate that asks ``--thinking-guard``'s decision model about each paragraph of thinking, or None."""

        config = prepared.guard
        if config is None:
            return None
        request, session = last_user_text(body.get("messages")), [None]

        def ask(reasoning: str) -> float:     # one check at a time, so the session needs no lock
            p, session[0] = decide(config, request, reasoning, session[0])
            return p

        def release() -> None:                # a check still running may open the session after this: it expires
            if session[0]:
                end_session(config, session[0])

        return ThinkGuard(ask, config.threshold, release=release,
                          think_end=self.tok.token_to_id("</think>"), model=config.model, gap=config.gap,
                          decode=lambda ids: self.tok.decode(ids, skip_special_tokens=False),
                          encode=lambda text: self.tok.encode(text, add_special_tokens=False).ids)

    def _call_probe(self) -> str:
        """A call to ``tfprobe_fn`` as this template renders it, "" when it renders none (read once)."""

        if not hasattr(self, "_probe_text"):
            try:
                self._probe_text = self.template.render(CALL_PROBE, tools=None, enable_thinking=False)
            except Exception:  # noqa: BLE001 - a template that renders no calls: the opener alone
                self._probe_text = ""
        return self._probe_text

    def _call_opener(self) -> str | None:
        """The opener of this template's own calls (``call_opener`` of the probe), None when it renders none (read
        once)."""

        if not hasattr(self, "_opener"):
            self._opener = call_opener(self._call_probe())
        return self._opener

    def _call_gate(self, prompt: list[int], tools: list[dict[str, Any]]) -> CallGate:
        """The gate a required tool call needs, from this template's call markup and the rendered prompt."""

        if not hasattr(self, "_form"):
            openers = [o for o in ("<tool_call>", "<|tool_call>") if self.tok.token_to_id(o) is not None]
            self._form = (call_format(self._call_probe(), "tfprobe_fn", openers)
                          or ((openers[0], None, None) if openers else None))
        if self._form is None:
            raise RequestError('tool_choice "required" or a named function needs a chat template that marks tool calls '
                               '(<tool_call> or <|tool_call>), and this one does not: send "auto"')
        opener, lead, tail = self._form
        eos = set(self.engine.eos)

        def text(token: int) -> str:
            return self.tok.decode([token], skip_special_tokens=False)

        def blank(token: int) -> bool:
            return token not in eos and not text(token).strip()

        think = [-1 if self.tok.token_to_id(t) is None else self.tok.token_to_id(t) for t in ("<think>", "</think>")]
        names = [str((t.get("function") or t).get("name") or "") for t in tools] if lead is not None else []
        return CallGate.after_prompt(prompt, self.tok.token_to_id(opener), blank, think_open=think[0],
                                     think_end=think[1], text=text, lead=lead or "", names=names, tail=tail or "",
                                     encode=lambda t: list(self.tok.encode(t, add_special_tokens=False).ids))


def token_sha(tokens: list[int]) -> str:
    """A reply's token ids, hashed as the Mac server does: drafted and ``"draft": false`` replies must match."""

    return hashlib.sha256(",".join(str(int(t)) for t in tokens).encode()).hexdigest()[:12]


def print_done(prompt: int, cached: int, thinking: bool, out: list[int], finish: str, stats: dict[str, Any],
               request: Any) -> None:
    """The Mac server's ``done`` line for a finished reply; tok/s runs from the first token to the last."""

    ended = time.perf_counter()
    first, started = getattr(request, "first", None), getattr(request, "started", ended)
    decode = ended - first if first is not None else 0.0
    rate = (len(out) - 1) / decode if decode > 0 and len(out) > 1 else 0.0
    print(f"[tensorfold] done req-{uuid.uuid4().hex[:12]} prompt={prompt} cached={cached} thinking={thinking} "
          f"tokens={len(out)} sha={token_sha(out)} finish={finish} tok/s={rate:.1f} "
          f"ttft={(first - started) if first is not None else -1:.2f}s prefill={stats.get('prefill_s', -1):.2f}s "
          f"rounds={stats.get('rounds', 0)} accepted={stats.get('accepted', 0)}/{stats.get('drafted', 0)}",
          flush=True)


def cut_calls(text: str, tools: list[dict[str, Any]], streamer: ToolCallStreamer,
              max_calls: int | None) -> tuple[str, list[dict[str, Any]], int, list[dict[str, Any]]] | None:
    """A reply ``max_tokens`` cut inside a call to an offered tool: its content without the envelope, its calls with
    the cut one last (arguments as far as the model wrote them), how many of them streamed as deltas, and the deltas
    still to send. None when it ends elsewhere, so the envelope stays text (upstream #1238, #1298).

    An XML call streamed from ``<function=``, so the stream's own record is the call; a GLM call streams only once
    closed, so its cut is read from the text."""

    start = open_call(text)
    if start is None:
        return None
    content, closed = parse_tool_calls(text[:start], tools, max_calls=max_calls)
    closed = closed or []
    if max_calls is not None and len(closed) >= max_calls:
        return None
    deltas = streamer.feed(text, finished=True)         # the final text's last bytes, if the rounds had not sent them
    if streamer.open:
        if streamer.index != len(closed):               # the stream followed a call the parser did not take
            return None
        deltas += streamer.cut(text)
        call = streamer.calls[-1]
        cut = {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}
        return content, [*closed, cut], len(closed) + 1, deltas
    glm = cut_glm_call(text[start + len("<tool_call>"):], tools)
    if glm is None:
        return None
    cut = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": glm[0], "arguments": glm[1]}}
    return content, [*closed, cut], streamer.index + 1 if streamer.streamed else 0, deltas


from tensorfold.cuda.http import Server, make_handler, serve, usage_of  # noqa: E402,F401  (the HTTP side)


def last_user_text(messages: Any) -> str:
    """The text of the last user message, the request a thinking guard asks about; images and other parts left out."""

    for message in reversed(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, list):
                return "\n".join(p["text"] for p in content
                                 if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
            return content if isinstance(content, str) else ""
    return ""
