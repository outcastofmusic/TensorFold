"""weight_bf16's MXFP8 rows (local-inference-lab's QAD Qwen4 head) against the format module's reference dequant."""

import numpy as np
import torch

from tensorfold.cuda.nvfp4.format import dequant
from tensorfold.families.qwen4_exp.cuda.weights import mxfp8_bf16


def _mx(rows: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (rows, cols), generator=g, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0                                  # e4m3's NaN codes
    exps = torch.randint(110, 135, (rows, cols // 32), generator=g, dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn), exps


def test_mxfp8_rows_equal_the_reference_exactly():
    w, e = _mx(40, 256, 0)
    ref = torch.from_numpy(dequant("mxfp8", w.view(torch.uint8).numpy(), e.numpy()))
    got = mxfp8_bf16(w, e)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got.float(), ref.float())                       # bf16 holds every e4m3 x 2^k exactly


def test_mxfp8_rows_past_one_chunk():
    w, e = _mx(16384 + 7, 64, 1)
    got = mxfp8_bf16(w, e)
    ref = torch.from_numpy(dequant("mxfp8", w.view(torch.uint8).numpy(), e.numpy()))
    assert torch.equal(got.float(), ref.float())
    assert np.isfinite(got.float().numpy()).all()
