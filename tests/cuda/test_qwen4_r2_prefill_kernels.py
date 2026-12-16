"""The two exact prompt kernels of Qwen4 round 2 on the GPU: they write the old kernels' bytes.

``bf16._b16mm_pipe`` (TENSORFOLD_HC_DOWN_PIPE) against ``_b16mm`` + ``_reduce`` and ``_b16mm_ks``, on Qwen4's HC down
projection ([260, 8192] with the inject rows, [256, 8192] without), FP4-Local's [324, 10240] and a [68, 512] at SK 2
and 4, at chunk rows 129 to 16,384, for every launch the window's bench tries. Then block FP8's wider prompt tiles
(``qmmf.cu`` ``by_tile``, TENSORFOLD_QMMF_TILE 1-6) against the 64x64 tile on C1's dense shapes, and each row's bytes
as a 16-row decode window computes them."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
if torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("these prompt kernels are tuned for sm_12x (GB10)", allow_module_level=True)

from tensorfold.cuda.kernels import qmm  # noqa: E402
from tensorfold.cuda.nvfp4 import linear  # noqa: E402
from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import bf16  # noqa: E402

DEV = "cuda"
# the flat launches tools/bench_r2_prefill.py times: each must keep the bytes. The unrolled ones (flat=False) put a
# whole slice's NB blocks in every pipeline stage, 196,608-294,912 bytes of shared memory on Qwen4's down projection
# (NB 4), and GB10 allows 101,376, so Triton refuses them (G3, 13 Dec); ``pipe_from`` refuses them too.
PIPES = [bf16.Pipe(bm, bn, warps, stages, True)
         for bm, bn, warps, stages in ((128, 64, 4, 3), (128, 64, 8, 3), (128, 64, 4, 4), (64, 64, 4, 4),
                                       (128, 128, 8, 3), (64, 128, 4, 3), (128, 32, 4, 4), (128, 256, 8, 2))]


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _rand(shape, g, scale=1.0):
    return (torch.randn(shape, generator=g, device=DEV) * scale).to(torch.bfloat16)


def _down_inputs(n, k, rows):
    g = torch.Generator(device=DEV).manual_seed(rows * 7 + n + k)
    b = bf16.B16(_rand((n, k), g, 0.02), n, k)
    x = _rand((rows, k), g)
    x[rows // 2] = 0.0                                   # every slice -0.0 or 0.0
    x[rows - 1, : k // 2] = -x[rows - 1, k // 2:]        # slices that cancel
    x[1, : k // 2] = -0.0
    return x, b


@pytest.mark.parametrize("n, k, sk", [(260, 8192, None), (256, 8192, None), (324, 10240, None), (68, 512, 2),
                                      (68, 512, 4)])
@pytest.mark.parametrize("rows", [129, 300, 4096])
@pytest.mark.parametrize("f32", [True, False])
def test_the_pipelined_down_projection_writes_the_old_bytes(n, k, sk, rows, f32):
    x, b = _down_inputs(n, k, rows)
    assert bf16.inner_k_fits(rows, k, sk or bf16.split_k(n, k))
    old = bf16.matmul(x, b, f32=f32, sk=sk)
    ks = bf16.matmul(x, b, f32=f32, sk=sk, inner_k=True, pipe=None) if bf16.PIPE is None else old
    assert _same(old, ks)
    for p in PIPES if k == 8192 else PIPES[:4]:      # every launch on Qwen4's shapes, four on the others
        new = bf16.matmul(x, b, f32=f32, sk=sk, inner_k=True, pipe=p)
        assert _same(old, new), (n, k, sk, rows, f32, p)


@pytest.mark.parametrize("n", [260, 256])
def test_at_qwen4s_widest_piece_the_pipelined_down_projection_writes_the_old_bytes(n):
    x, b = _down_inputs(n, 8192, 16384)
    old = bf16.matmul(x, b, f32=True)
    for p in PIPES:
        assert _same(old, bf16.matmul(x, b, f32=True, inner_k=True, pipe=p)), (n, p)
        one = bf16.matmul(x[-129:].contiguous(), b, f32=True, inner_k=True, pipe=p)
        assert _same(one, old[-129:]), (n, p)            # a row's bytes do not depend on its chunk


def _fp8g(n, k, seed=7):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, k), generator=g, dtype=torch.uint8)
    w[(w & 0x7F) >= 0x70] = 0x30                         # finite e4m3, below 2^7
    scale_inv = torch.rand((-(-n // 128), k // 128), generator=g) * 0.02 + 0.004
    return Fp8BlockLinear.from_checkpoint(w.cuda().view(torch.float8_e4m3fn), scale_inv.cuda())


# C1's dense FP8 1x64 shapes: DeltaNet in_proj qkv + z [12288, 2048] (SK 1), attention q/k/v and the indexer
# [9856, 2048] (SK 2), o_proj and out_proj [2048, 4096] (SK 4), the shared expert's gate + up [1024, 2048] (SK 8) and
# down [2048, 512] (SK 1), and an n that is no multiple of 128 (a wide block's last tile passes the padding)
SHAPES = [(12288, 2048), (9856, 2048), (2048, 4096), (1024, 2048), (2048, 512), (2500, 2048)]


@pytest.mark.parametrize("n, k", SHAPES)
@pytest.mark.parametrize("rows", [256, 300, 4096])
def test_block_fp8s_wider_prompt_tiles_write_the_64_row_tiles_bytes(n, k, rows):
    lin = _fp8g(n, k)
    x = (torch.randn((rows, k), generator=torch.Generator().manual_seed(rows + n)) * 0.6).to(torch.bfloat16).cuda()
    x[3] = 0.0
    old = linear._matmul(linear.FP8G, lin.w8, lin.bs, 1.0, n, k, lin.npad, x, None, tile=(0, 0))
    for tile in sorted(linear.TILES):
        new = linear._matmul(linear.FP8G, lin.w8, lin.bs, 1.0, n, k, lin.npad, x, None, tile=(tile, tile))
        assert _same(old, new), (n, k, rows, tile, qmm.split_k(n, k))
    for r0 in (0, 16, rows - 16):                        # decode windows: 16 rows on the lane tiles
        assert _same(lin(x[r0:r0 + 16].contiguous()), old[r0:r0 + 16]), r0


@pytest.mark.parametrize("n, k", SHAPES[:2])
def test_at_16384_rows_block_fp8s_wider_tiles_write_the_same_bytes(n, k):
    lin = _fp8g(n, k, seed=11)
    x = (torch.randn((16384, k), generator=torch.Generator().manual_seed(n)) * 0.6).to(torch.bfloat16).cuda()
    old = linear._matmul(linear.FP8G, lin.w8, lin.bs, 1.0, n, k, lin.npad, x, None, tile=(0, 0))
    for tile in sorted(linear.TILES):
        assert _same(old, linear._matmul(linear.FP8G, lin.w8, lin.bs, 1.0, n, k, lin.npad, x, None, tile=(tile, tile))), tile
