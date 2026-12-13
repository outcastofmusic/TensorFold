"""Hy4-flash's prompt log probabilities on the CPU, against transformers' logits of the tiny checkpoint (the goldens
of ``test_hy4_flash_cpu``) and against the engine's own every-row forward: the prefill heads every prompt row of each
chunk in blocks, and position ``p`` holds ``log P(prompt[p] | prompt[:p])``."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_hy4_flash_cpu import _engine, checkpoint, goldens, weights  # noqa: F401  (fixtures)

pytestmark = pytest.mark.torch


def _scored(e, ids, top=2):
    from tensorfold.engine.probabilities import PromptProbabilities
    from tensorfold.families.hy4_flash.cuda.model import prefill

    rows = PromptProbabilities(top, len(ids), 1)
    first = prefill(e, ids, None, probabilities=rows)
    return rows, first


@pytest.mark.parametrize("prefill_rows", [7, 64])
def test_prompt_rows_match_transformers(weights, goldens, prefill_rows):  # noqa: F811
    import torch

    ids = goldens["long_ids"].tolist()
    rows, first = _scored(_engine(weights, goldens, "long", prefill_rows=prefill_rows), ids)
    want = torch.log_softmax(torch.from_numpy(goldens["long_logits"]).float(), -1).numpy()
    got = np.array([row["logprob"] for row in rows.prompt_rows(ids)])
    ref = np.array([want[p - 1, ids[p]] for p in range(1, len(ids))])
    span = np.abs(goldens["long_logits"]).max()
    assert np.abs(got - ref).max() < 0.04 * span, np.abs(got - ref).max()
    assert rows.emitted([first])[0]["id"] == first          # the reply's first row, at position len(prompt)


def test_prompt_rows_equal_the_engines_own_every_row_logits(weights, goldens):  # noqa: F811
    """The same chunks through ``forward(every=True)``: the scored rows are those logits' log-softmax, ranks
    included."""

    import torch

    ids = goldens["long_ids"].tolist()
    rows, _ = _scored(_engine(weights, goldens, "long", prefill_rows=7), ids)
    e = _engine(weights, goldens, "long", prefill_rows=7)
    logits = torch.cat([e.forward(ids[s:s + 7], prompt=True, every=True) for s in range(0, len(ids), 7)]).float()
    want = torch.log_softmax(logits, -1)
    for p, row in enumerate(rows.prompt_rows(ids), start=1):
        assert row["logprob"] == pytest.approx(float(want[p - 1, ids[p]]), abs=1e-4)
        assert row["rank"] == int((logits[p - 1] > logits[p - 1, ids[p]]).sum()) + 1
        assert [t for t, _ in row["top"]] == torch.topk(logits[p - 1], 2).indices.tolist()


def test_a_kept_state_cannot_score_a_prompt(weights, goldens):  # noqa: F811
    from tensorfold.engine.probabilities import PromptProbabilities
    from tensorfold.families.hy4_flash.cuda.model import prefill

    ids = goldens["long_ids"].tolist()
    e = _engine(weights, goldens, "long")
    with pytest.raises(ValueError, match="fresh prefill"):
        prefill(e, ids, None, resume={"pos": 10}, probabilities=PromptProbabilities(0, len(ids), 1))
