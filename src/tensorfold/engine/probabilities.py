"""Request-owned target probabilities, keyed by absolute position across replay."""

import math


class Probabilities:
    """Rows for positions ``start`` .. ``start + count - 1``. ``prompt``: the request also asks for its prompt's
    rows (``PromptProbabilities``), which only a fresh prefill computes."""

    prompt = False

    def __init__(self, top: int, start: int, count: int):
        self.top, self.start, self.count = top, start, count
        self.rows: dict[int, dict] = {}

    def add(self, positions, tokens, values, top_ids, top_values, ranks=None):
        ranks = [None] * len(tokens) if ranks is None else ranks
        for pos, token, value, ids, scores, rank in zip(positions, tokens, values, top_ids, top_values, ranks,
                                                        strict=True):
            if not self.start <= pos < self.start + self.count:
                continue
            if not all(math.isfinite(x) for x in (value, *scores)):
                raise RuntimeError("target log probabilities are not finite")
            row = {"id": int(token), "logprob": value, "top": list(zip(ids, scores, strict=True))}
            if rank is not None:
                row["rank"] = int(rank)
            old = self.rows.get(pos)
            if old is not None and old != row:
                raise RuntimeError("a replay changed the target log probabilities")
            self.rows[pos] = row

    def at(self, start: int, tokens):
        """The rows of ``tokens`` at positions ``start`` onward; RuntimeError when one is missing or names another
        token."""

        rows = [self.rows.get(start + i) for i in range(len(tokens))]
        if any(row is None for row in rows) or [row["id"] for row in rows] != [int(t) for t in tokens]:
            raise RuntimeError("target probabilities do not match the tokens")
        return rows

    def emitted(self, tokens):
        return self.at(self.start, tokens)


class PromptProbabilities(Probabilities):
    """The prompt's rows too: position ``p`` holds ``log P(prompt[p] | prompt[:p])`` for 1 <= p < len(prompt), then
    the reply's rows from ``len(prompt)``. Each row carries the token's rank in the vocabulary (1 is the most likely),
    as vLLM's ``prompt_logprobs`` reports it."""

    prompt = True
    ranks = True

    def __init__(self, top: int, prompt_len: int, count: int):
        super().__init__(top, 1, prompt_len - 1 + count)
        self.prompt_len = prompt_len

    def prompt_rows(self, prompt):
        """Rows for prompt positions 1 .. len(prompt) - 1."""

        return self.at(1, list(prompt)[1:])

    def emitted(self, tokens):
        return self.at(self.prompt_len, tokens)


class LabelProbabilities(Probabilities):
    """Collect label logits and full-vocabulary logsumexp only at the prompt's final position."""

    def __init__(self, labels, start: int):
        super().__init__(0, start, 1)
        self.labels = [int(token) for token in labels]
        self.label_logits: list[float] | None = None
        self.logsumexp: float | None = None

    def add_labels(self, position: int, logits: list[float], logsumexp: float) -> None:
        if position == self.start:
            self.label_logits, self.logsumexp = logits, logsumexp
