"""The EXL3 experts' fitted scratch (``Scratch(unstaged_rows=)``) and Hy4's whole-chunk window
(``TF_HY4_EXL3_WINDOW``), CPU: the buffers a 2,048-row window takes at Hy4's shape, Y in the gate and up rows' storage,
the refusals, and the flag. tests/cuda/test_exl3_fitted_window.py checks the bits on the GPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.torch

ROOT = Path(__file__).resolve().parents[1]
# Hy4-flash's routed experts: 512 of 1,536 -> 1,536 -> 1,536, top 16, 3.5 bits (rate code 7) in 0xBakeer's pack
HY4 = {"dims": 1536, "width": 1536, "count": 512, "k2_gu": (7, 7), "k2_d": (7, 7), "aligned": True}
SLOTS = 16


def layer(**kw):
    return SimpleNamespace(**{**HY4, **kw})


def test_a_2048_row_window_holds_less_than_todays_512_row_scratch_and_the_chunks_slots():
    from tensorfold.cuda.exl3.experts import Scratch

    fitted = Scratch(layer(), 2048, SLOTS, device="cpu", unstaged_rows=32)
    today = Scratch(layer(), 512, SLOTS, device="cpu")
    slots = 2048 * SLOTS * 1536 * 4            # the fp32 slots Hy4 allocates for a chunk around today's windows
    P = 2048 * SLOTS
    assert fitted.z.numel() == 2 * 1536 * P    # one fp32 total a matrix: gate and up
    assert today.z.numel() == 2 * 4 * 1536 * 512 * SLOTS
    assert fitted.nbytes() < today.nbytes() + slots
    assert round(fitted.nbytes() / 1e6) == 709 and round((today.nbytes() + slots) / 1e6) == 731


def test_the_fitted_y_reuses_the_gate_and_up_rows_and_the_full_layout_keeps_its_own():
    from tensorfold.cuda.exl3.experts import Scratch

    s = Scratch(layer(), 64, SLOTS, device="cpu", unstaged_rows=32)
    P = 64 * SLOTS
    assert s.y.shape == (P, 1536) and s.y.dtype.itemsize == 4
    assert s.y.untyped_storage().data_ptr() == s.xg.untyped_storage().data_ptr() == s.xu.untyped_storage().data_ptr()
    assert s.xu.data_ptr() == s.xg.data_ptr() + P * 1536 * 2
    full = Scratch(layer(), 64, SLOTS, device="cpu")
    assert len({t.untyped_storage().data_ptr() for t in (full.y, full.xg, full.xu)}) == 3


@pytest.mark.parametrize("kw", [{"aligned": False}, {"k2_gu": (16, 16)}, {"k2_d": (12, 12)}])
def test_a_fitted_scratch_needs_staged_prompt_windows(kw):
    from tensorfold.cuda.exl3.experts import Scratch

    with pytest.raises(ValueError, match="staged"):
        Scratch(layer(**kw), 128, SLOTS, device="cpu", unstaged_rows=32)


def test_unstaged_rows_stay_decode_windows():
    from tensorfold.cuda.exl3.experts import PROMPT_ROWS, Scratch

    with pytest.raises(ValueError, match="prompts"):
        Scratch(layer(), 256, SLOTS, device="cpu", unstaged_rows=PROMPT_ROWS + 1)


def test_routed_refuses_a_window_the_fitted_split_sums_cannot_hold(monkeypatch):
    """A decode-layout window above ``unstaged_rows`` would write K-split partials past Z: refused before any launch."""

    from tensorfold.cuda.exl3 import experts

    class Launched(Exception):
        pass

    def no_kernels():
        raise Launched

    monkeypatch.setattr(experts, "_ext", no_kernels)
    s = experts.Scratch(layer(), 64, SLOTS, device="cpu", unstaged_rows=8)
    with pytest.raises(ValueError, match="split sums"):
        experts.routed(None, None, None, layer(), s, None, 40, prompt=False)
    for rows, prompt in ((8, False), (40, True), (64, True)):       # these fit: the call reaches the kernels
        with pytest.raises(Launched):
            experts.routed(None, None, None, layer(), s, None, rows, prompt=prompt)


def _import_model(window: str | None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "TF_HY4_EXL3_WINDOW"}
    if window is not None:
        env["TF_HY4_EXL3_WINDOW"] = window
    code = "from tensorfold.families.hy4_flash.cuda import model; print(model.EXL3_WINDOW)"
    return subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True, cwd=ROOT)


@pytest.mark.parametrize("window,want", [(None, "512"), ("2048", "2048"), ("1024", "1024")])
def test_the_window_flag_defaults_to_todays_512_rows(window, want):
    r = _import_model(window)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == want


def test_a_window_the_kernels_were_not_checked_at_is_refused():
    r = _import_model("700")
    assert r.returncode != 0 and "TF_HY4_EXL3_WINDOW=700" in r.stderr


def test_run_sh_passes_the_window_with_the_pack():
    text = (ROOT / "run.sh").read_text()
    block = text[text.index('if [ -n "$exl3" ]; then'):]
    block = block[:block.index("    fi\n")]
    assert "local window=${HY4_EXL3_WINDOW-2048}" in block           # on by default with the pack, empty: unset
    assert '-e "TF_HY4_EXL3_WINDOW=$window"' in block
