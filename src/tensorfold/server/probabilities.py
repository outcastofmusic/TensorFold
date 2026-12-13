"""Validate probability requests before generation or stream headers."""

import json
from dataclasses import dataclass
from typing import Any

from tensorfold.server.errors import RequestError


def probability_options(body: dict[str, Any], *, supported: bool = False) -> int | None:
    count = body.get("n")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count != 1):
        raise RequestError("n must be 1; multiple choices are not supported")
    enabled = body.get("logprobs")
    if enabled is not None and not isinstance(enabled, bool):
        raise RequestError("logprobs must be a boolean or null")
    top = body.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20):
        raise RequestError("top_logprobs must be an integer between 0 and 20, or null")
    if top is not None and not enabled:
        raise RequestError("top_logprobs requires logprobs: true")
    if not enabled:
        return None
    if not supported:
        raise RequestError("logprobs are not supported by this model or backend")
    return top or 0


MOST_ALTERNATIVES = 20


def _count(body: dict[str, Any], name: str, meaning: str) -> int | None:
    value = body.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MOST_ALTERNATIVES:
        raise RequestError(f"{name} must be an integer from 0 to {MOST_ALTERNATIVES} ({meaning}), or null")
    return value


@dataclass(frozen=True)
class CompletionProbabilities:
    """A text completion's probability fields. ``top``: the legacy integer ``logprobs``, the alternatives each listed
    token carries (None: no logprobs); ``echo``: the prompt comes back before the reply, and with ``top`` its tokens
    are listed too; ``prompt_top``: vLLM's ``prompt_logprobs``, the alternatives each prompt token carries."""

    top: int | None = None
    echo: bool = False
    prompt_top: int | None = None

    @property
    def prompt(self) -> bool:
        """Whether the prompt's own rows are scored, which only a fresh prefill computes."""

        return self.prompt_top is not None or (self.echo and self.top is not None)

    @property
    def width(self) -> int:
        """The alternatives a row collects: enough for both lists."""

        return max(self.top or 0, self.prompt_top or 0)


def completion_probability_options(body: dict[str, Any], chat: bool) -> CompletionProbabilities:
    """``echo``, the integer ``logprobs`` and ``prompt_logprobs`` of ``/v1/completions`` (OpenAI's legacy fields and
    vLLM's). A chat request sends none of them; its boolean ``logprobs`` is ``probability_options``'."""

    if chat:
        named = [name for name in ("echo", "prompt_logprobs") if body.get(name) is not None and body[name] is not False]
        if named:
            raise RequestError(f"{' and '.join(named)} {'is a field' if len(named) == 1 else 'are fields'} of "
                               "/v1/completions; a chat request sends logprobs and top_logprobs")
        return CompletionProbabilities()
    if body.get("top_logprobs") is not None:
        raise RequestError("top_logprobs is a chat field; /v1/completions takes an integer logprobs")
    echo = body.get("echo")
    if echo is not None and not isinstance(echo, bool):
        raise RequestError("echo must be a boolean or null")
    top = None if body.get("logprobs") is False else _count(body, "logprobs", "the alternatives each token lists")
    return CompletionProbabilities(top, bool(echo), _count(body, "prompt_logprobs",
                                                             "the alternatives each prompt token lists"))


class TokenBytes:
    """ByteLevel token bytes remain intact when a token contains only part of UTF-8."""

    def __init__(self, tokenizer):
        try:
            decoder = json.loads(tokenizer.decoder.__getstate__())
        except (AttributeError, TypeError, ValueError):
            decoder = {}
        if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
            raise RequestError("logprobs require a ByteLevel tokenizer")
        present = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        chars = list(present)
        missing = [b for b in range(256) if b not in present]
        self.decode = dict(zip(map(chr, chars + list(range(256, 256 + len(missing)))), present + missing))
        self.tokenizer = tokenizer
        self.added = tokenizer.get_added_tokens_decoder()
        self.cache = {}

    def token(self, token_id):
        if token_id not in self.cache:
            added = self.added.get(token_id)
            piece = self.tokenizer.id_to_token(token_id)
            if piece is None:
                value = {"token": "", "bytes": None}
            else:
                raw = b"".join(bytes([self.decode[c]]) if c in self.decode else c.encode("utf-8") for c in piece)
                value = {"token": raw.decode("utf-8", errors="replace"),
                         "bytes": None if added is not None and added.special else list(raw)}
            self.cache[token_id] = value
        return self.cache[token_id]

    def format(self, rows, ends):
        return {"content": [{**self.token(row["id"]), "logprob": row["logprob"],
                             "top_logprobs": [{**self.token(token), "logprob": value}
                                             for token, value in row["top"]]}
                            for row in rows if row["id"] not in ends]}

    def legacy(self, prompt: list[int] | None, prompt_rows: list[dict], rows: list[dict], top: int, offset: int,
               ends=()) -> dict[str, Any]:
        """OpenAI's legacy completion ``logprobs``: ``tokens``, ``token_logprobs``, ``top_logprobs`` (each listed
        token with ``top`` alternatives) and ``text_offset``, the echoed ``prompt``'s tokens first (None: not echoed).
        The prompt's first token has no row, since nothing precedes it, so its value is null, as vLLM's. ``offset``:
        where the first listed token starts in the text. End tokens the text leaves out are left out here too."""

        listed = ([(prompt[0], None), *((row["id"], row) for row in prompt_rows)] if prompt else [])
        listed += [(row["id"], row) for row in rows if row["id"] not in ends]
        tokens, values, tops, offsets = [], [], [], []
        for token, row in listed:
            text = self.token(token)["token"]
            tokens.append(text)
            values.append(None if row is None else row["logprob"])
            tops.append(None if row is None else
                        {text: row["logprob"], **{self.token(alt)["token"]: value for alt, value in row["top"][:top]}})
            offsets.append(offset)
            offset += len(text)
        return {"tokens": tokens, "token_logprobs": values, "top_logprobs": tops, "text_offset": offsets}

    def prompt_logprobs(self, prompt: list[int], rows: list[dict], top: int) -> list[dict | None]:
        """vLLM's ``prompt_logprobs``: null for the first prompt token, then for each token a map from token id to its
        ``logprob``, ``rank`` and ``decoded_token``, the token itself first and then ``top`` alternatives."""

        listed: list[dict | None] = [None]
        for token, row in zip(prompt[1:], rows, strict=True):
            entry = {str(token): {"logprob": row["logprob"], "rank": row["rank"],
                                  "decoded_token": self.token(token)["token"]}}
            for rank, (alt, value) in enumerate(row["top"][:top], start=1):
                entry.setdefault(str(alt), {"logprob": value, "rank": rank, "decoded_token": self.token(alt)["token"]})
            listed.append(entry)
        return listed
