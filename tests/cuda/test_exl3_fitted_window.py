"""One 2,048-row window on the fitted scratch (``Scratch(unstaged_rows=)``) against today's four 512-row windows on
the full layout, at Hy4-flash's expert shape (1,536 <-> 1,536, 3.5-bit mul1, 16 slots, the clamped bf16 SwiGLU):

- the fp32 slots Hy4 reads, bit for bit, under uniform and skewed routing (experts holding hundreds of rows);
- the combined rows (``wts``, the Flash Next and GLM call) bit for bit;
- decode windows (1 to 32 rows, the unstaged launches) on the fitted scratch, bit for bit;
- a planted control: one flipped trellis word changes the bytes the comparison sees.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

from tensorfold.cuda.exl3 import experts
from tests.cuda.exl3_layers import _scale, _trellis

D = I = 1536
SLOTS, WORDS, LIMIT = 16, 56, 7.0          # Hy4: top 16, 3.5 bits (56 int16 a tile), swiglu_limit 7
_built: dict = {}


def _layer(E: int):
    if E not in _built:
        _built.clear()
        torch.cuda.empty_cache()
        g = torch.Generator().manual_seed(E)
        mats = {p: [] for p in ("gate", "up", "down")}
        for _ in range(E):
            for p, (k, n) in (("gate", (D, I)), ("up", (D, I)), ("down", (I, D))):
                mats[p].append((_trellis(k, n, WORDS, g), _scale(k, 1 / 40, g), _scale(n, 0.5, g)))
        _built[E] = experts.prepare(mats["gate"], mats["up"], mats["down"], "mul1")
    return _built[E]


def _inputs(E: int, R: int, seed: int, hot: bool):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn((R, D), generator=g) * 0.5).to(torch.bfloat16).cuda()
    weights = torch.rand((E,), generator=g) ** (6 if hot else 0)
    pick = torch.stack([torch.multinomial(weights, SLOTS, generator=g) for _ in range(R)]).to(torch.int32).cuda()
    wts = (torch.rand((R, SLOTS), generator=g) * 0.2 + 0.05).cuda()
    return x, pick, wts


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _today(ex, x, pick, wts=None, window=512):
    """Hy4's call before the flag: windows of 512 rows on the full layout, into one fp32 buffer (or combined rows)."""

    R = x.shape[0]
    s = experts.Scratch(ex, window, SLOTS)
    prompt = R > 32
    if wts is not None:
        return torch.cat([experts.routed(x[a:a + window], pick[a:a + window], wts[a:a + window], ex, s, None,
                                         min(window, R - a), LIMIT, experts.ACT_BF16, prompt=prompt).clone()
                          for a in range(0, R, window)])
    y = torch.empty((R * SLOTS, D), dtype=torch.float32, device="cuda")
    for a in range(0, R, window):
        r = min(window, R - a)
        experts.routed(x[a:a + r], pick[a:a + r], None, ex, s, None, r, LIMIT, experts.ACT_BF16, prompt=prompt,
                       y=y[a * SLOTS:(a + r) * SLOTS])
    return y


def _fitted(ex, x, pick, wts=None, rows=2048):
    R = x.shape[0]
    s = experts.Scratch(ex, rows, SLOTS, unstaged_rows=32)
    return experts.routed(x, pick, wts, ex, s, None, R, LIMIT, experts.ACT_BF16, prompt=R > 32).clone()


@pytest.mark.parametrize("E,hot", [(512, False), (512, True), (64, False)])
@pytest.mark.parametrize("R", [2048, 600])
def test_one_window_writes_todays_slots(E, hot, R):
    ex = _layer(E)
    x, pick, _ = _inputs(E, R, 10 * R + hot, hot)
    want, got = _today(ex, x, pick), _fitted(ex, x, pick)
    assert torch.equal(_bits(got), _bits(want))


@pytest.mark.parametrize("hot", [False, True])
def test_one_window_writes_todays_combined_rows(hot):
    ex = _layer(512)
    x, pick, wts = _inputs(512, 2048, 7 + hot, hot)
    assert torch.equal(_bits(_fitted(ex, x, pick, wts)), _bits(_today(ex, x, pick, wts)))


@pytest.mark.parametrize("R", [1, 5, 16, 32])
def test_decode_windows_on_the_fitted_scratch_keep_their_bits(R):
    ex = _layer(512)
    x, pick, _ = _inputs(512, R, R, False)
    assert torch.equal(_bits(_fitted(ex, x, pick)), _bits(_today(ex, x, pick)))


def test_a_flipped_trellis_word_changes_the_bytes():
    ex = _layer(512)
    x, pick, _ = _inputs(512, 2048, 3, False)
    before = _fitted(ex, x, pick)
    t = ex.keep[int(pick[0, 0])]                  # gate trellis of row 0's first expert
    saved = t.view(-1)[0].clone()
    try:
        t.view(-1)[0] ^= 0x5555
        assert not torch.equal(_bits(_fitted(ex, x, pick)), _bits(before))
    finally:
        t.view(-1)[0] = saved
