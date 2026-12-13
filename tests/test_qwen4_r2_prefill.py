"""Two prompt kernels that keep the old bytes, on the CPU: the pipelined HC down projection (``bf16._b16mm_pipe``,
TENSORFOLD_HC_DOWN_PIPE) and block FP8's wider prompt tiles (``qmmf.cu`` ``by_tile``, TENSORFOLD_QMMF_TILE). Here: the
flags, which kernel each shape launches, and in the Triton interpreter that ``_b16mm_pipe`` writes ``_b16mm`` +
``_reduce``'s bytes. tests/cuda/test_qwen4_r2_prefill_kernels.py checks both kernels' bytes on the GPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from tensorfold.cuda.nvfp4 import linear  # noqa: E402
from tensorfold.families.qwen4_exp.cuda import bf16  # noqa: E402


@pytest.mark.parametrize("value, want", [
    ("", None), ("0", None), (" 0 ", None),
    ("1", bf16.Pipe()),
    ("128x64x8x3", bf16.Pipe(128, 64, 8, 3, False)),
    ("64x128x4x4:flat", bf16.Pipe(64, 128, 4, 4, True)),
    ("128x32x4x2:unroll", bf16.Pipe(128, 32, 4, 2, False)),
])
def test_the_hc_down_flag_reads_off_on_or_a_tile(value, want):
    assert bf16.pipe_from(value) == want


@pytest.mark.parametrize("value", ["2", "on", "128x64x8", "128x64x8x3:fast", "96x64x4x3", "128x64x16x3",
                                   "128x48x4x3", "128x64x4x6"])
def test_the_hc_down_flag_refuses_anything_else(value):
    with pytest.raises(ValueError, match="TENSORFOLD_HC_DOWN_PIPE"):
        bf16.pipe_from(value)


class _Launch:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((self.name, tuple(grid), kw))


@pytest.fixture
def kernels(monkeypatch):
    calls: list = []
    for name in ("_b16mm", "_b16mm_ks", "_b16mm_pipe", "_reduce"):
        monkeypatch.setattr(bf16, name, _Launch(name, calls), raising=False)
    monkeypatch.setattr(bf16, "HAS_TRITON", True)
    monkeypatch.setattr(bf16, "PIPE", None)
    return calls


def _down(rows, n=260, k=8192, pipe=None, inner_k=True, sk=None):
    x = torch.zeros((rows, k), dtype=torch.bfloat16)
    return bf16.matmul(x, bf16.B16(torch.zeros((n, k), dtype=torch.bfloat16), n, k), f32=True, inner_k=inner_k,
                       pipe=pipe, sk=sk)


@pytest.mark.parametrize("rows, pipe, programs", [
    (4096, bf16.Pipe(), 32 * 5), (16384, bf16.Pipe(), 128 * 5), (129, bf16.Pipe(), 2 * 5),
    (16384, bf16.Pipe(64, 128, 4, 3), 256 * 3), (4096, bf16.Pipe(128, 256, 8, 3, True), 32 * 2)])
def test_qwen4s_hc_down_runs_one_program_per_row_block_and_column_tile(kernels, rows, pipe, programs):
    """Qwen4's [260, 8192] down projection (hc_lowrank 256 + 4 streams, 4 x 2,048): SK 32 at 4 blocks a slice."""

    _down(rows, pipe=pipe)
    (name, grid, kw), = kernels
    assert name == "_b16mm_pipe" and grid == (programs,)
    assert (kw["SK"], kw["K"] // kw["SK"] // kw["BK"]) == (32, 4)
    assert (kw["BM"], kw["BLOCK_N"], kw["num_warps"], kw["num_stages"], kw["FLAT"]) == (
        pipe.bm, pipe.block_n, pipe.num_warps, pipe.num_stages, pipe.flat)
    assert kw["NT"] == -(-260 // pipe.block_n)


def test_the_flag_set_at_import_picks_the_pipelined_kernel(kernels, monkeypatch):
    monkeypatch.setattr(bf16, "PIPE", bf16.Pipe(128, 64, 8, 3))
    _down(2048)
    (name, _, kw), = kernels
    assert (name, kw["num_warps"]) == ("_b16mm_pipe", 8)


@pytest.mark.parametrize("rows, n, k, sk, inner_k, want", [
    (2048, 260, 8192, None, True, ["_b16mm_ks"]),             # flag off: the old fused launch
    (128, 260, 8192, None, True, ["_b16mm", "_reduce"]),      # decode windows and short chunks keep theirs
    (512, 128, 2048, None, True, ["_b16mm", "_reduce"]),      # one block a slice: the add would fold into the dot
    (2048, 260, 8192, None, False, ["_b16mm", "_reduce"]),    # the final read-out never asks for inner_k
])
def test_shapes_the_fusion_does_not_take_keep_their_launches(kernels, rows, n, k, sk, inner_k, want):
    pipe = None if want == ["_b16mm_ks"] else bf16.Pipe()
    _down(rows, n, k, pipe=pipe, inner_k=inner_k, sk=sk)
    assert [name for name, _, _ in kernels] == want


@pytest.mark.parametrize("value, want", [("", (0, 0)), ("0", (0, 0)), ("1", (1, 1)), ("6", (6, 6)), (" 3 ", (3, 3)),
                                         ("2,5", (2, 5)), ("0,1", (0, 1)), ("4,0", (4, 0))])
def test_the_qmmf_tile_flag_reads_off_a_tile_or_one_for_each_kind_of_shape(value, want):
    assert linear.tile_from(value) == want


@pytest.mark.parametrize("value", ["7", "-1", "128x128", "on", "1,2,3", "1,", "1,9"])
def test_the_qmmf_tile_flag_refuses_anything_else(value):
    with pytest.raises(ValueError, match="TENSORFOLD_QMMF_TILE"):
        linear.tile_from(value)


@pytest.mark.parametrize("mode, m, sk, tile, want", [
    (linear.FP8G, 4096, 1, (2, 5), -2),   # C1's DeltaNet in_proj [12288, 2048]: one slice, the first tile
    (linear.FP8G, 4096, 2, (2, 5), -5),   # its attention q/k/v [9856, 2048]: two slices, the second
    (linear.FP8G, 256, 4, (1, 1), -1),    # FUSED_ROWS on
    (linear.FP8G, 255, 4, (1, 1), 64),    # below FUSED_ROWS: the 64-row lane tiles and the cluster, as before
    (linear.FP8G, 16, 4, (1, 1), 16),     # a decode window
    (linear.FP8G, 4096, 2, (3, 0), 0),    # 0 for split shapes: one block sums its tile's slices, as before
    (linear.FP8G, 4096, 1, (0, 3), 64),   # 0 for one-slice shapes: the 64-row tile, as before
    (linear.MXFP8, 4096, 2, (3, 3), 0),   # other formats keep their tiles
    (linear.FP4, 4096, 1, (3, 3), 64),
])
def test_block_fp8_prompt_rows_take_the_wider_tile(mode, m, sk, tile, want):
    assert linear.prompt_bm(mode, m, sk, tile) == want


INTERPRETED = r"""
import sys
import torch
from tensorfold.families.qwen4_exp.cuda import bf16

def same(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))

g = torch.Generator().manual_seed(int(sys.argv[1]))
def rnd(*shape, scale=1.0):
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

pipes = [bf16.Pipe(), bf16.Pipe(64, 64, 4, 3, True), bf16.Pipe(128, 128, 8, 3), bf16.Pipe(64, 32, 4, 2, True),
         bf16.Pipe(128, 256, 8, 3)]
out = []
# Qwen4's HC down [260, 8192] at SK 32 (4 blocks a slice), and [68, 512] at SK 2 and 4 (4 and 2 blocks a slice)
for n, k, sks in ((260, 8192, (None,)), (68, 512, (2, 4))):
    b = bf16.B16(rnd(n, k, scale=0.05), n, k)
    for rows in (129, 200):
        x = rnd(rows, k)
        x[3] = 0.0                                            # every slice -0.0 or 0.0
        x[5, : k // 2] = -x[5, k // 2:]                       # slices that cancel
        x[7, : k // 2] = -0.0
        for sk in sks:
            for f32 in (True, False):
                old = bf16.matmul(x, b, f32=f32, sk=sk)
                for p in pipes:
                    new = bf16.matmul(x, b, f32=f32, sk=sk, inner_k=True, pipe=p)
                    out.append(("pipe", n, rows, sk, f32, p, same(old, new)))
bad = [o for o in out if not o[-1]]
print(len(out), "cases;", "differ:", bad)
sys.exit(1 if bad else 0)
"""


def test_the_pipelined_down_projection_writes_the_old_bytes_in_the_triton_interpreter(tmp_path):
    """The interpreter runs each dot as a numpy matmul, so this checks the slice boundaries, the -0.0 start of the
    slice totals, the adds' order and the program-to-tile map; the GPU test checks the tensor cores' bytes."""

    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
    env.pop(bf16.PIPE_ENV, None)
    run = subprocess.run([sys.executable, "-c", INTERPRETED, "13"], check=False, env=env, capture_output=True,
                         text=True, timeout=900, cwd=tmp_path)
    assert run.returncode == 0, (run.stdout[-3000:], run.stderr[-3000:])
    assert "differ: []" in run.stdout
