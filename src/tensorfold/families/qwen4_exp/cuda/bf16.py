"""The NVFP4 checkpoint's bf16 linears on a row-invariant Triton matmul, and a 4-bit copy for draft-only weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch

HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:
    HAS_TRITON = False

BN = 64
BK = 64                     # the K block a program reads a step (the split keeps slices whole blocks)
GS = 32                     # the MLX group size this module's quantize4 emits


@dataclass
class B16:
    """A BF16 matrix [n, k] as the checkpoint stores it."""

    weight: torch.Tensor      # [n, k] bf16, contiguous
    n: int
    k: int

    def nbytes(self) -> int:
        return self.weight.numel() * self.weight.element_size()


def make_b16(weight: torch.Tensor) -> B16:
    w = weight.to(torch.bfloat16).contiguous()
    return B16(w, int(w.shape[0]), int(w.shape[1]))


def split_k(n: int, k: int, target: int = 160, bk: int = BK) -> int:
    """K slices by the weight's shape alone: a power of two with whole BK blocks a slice."""

    tiles = -(-n // BN)
    blocks = k // bk
    sk = 1
    while sk < 32 and tiles * sk < target and blocks % (sk * 2) == 0 and blocks // (sk * 2) >= 1:
        sk *= 2
    return sk


if HAS_TRITON:
    @triton.jit
    def _b16mm(X, W, OUT, PART, M, x_stride,
               N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
               BLOCK_N: tl.constexpr, BK: tl.constexpr, F32: tl.constexpr):
        """x [M, K] @ W.T -> [M, N]: K in BK steps in order, a tensor-core dot each, fp32 accumulators."""

        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK               # whole BK blocks a slice (split_k picks SK for that)
        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):
            k0 = (pid_s * NB + i) * BK
            x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
            w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        out_mask = m_ok[:, None] & n_ok[None, :]
        if SK == 1:
            tl.store(OUT + rm[:, None] * N + rn[None, :], acc if F32 else acc.to(tl.bfloat16), mask=out_mask)
        else:
            tl.store(PART + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=out_mask)

    @triton.jit
    def _reduce(PART, OUT, total, SK: tl.constexpr, BLOCK: tl.constexpr, F32: tl.constexpr):
        """The K slices summed in slice order, one fp32 add a slice, in one launch for either output face."""

        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < total
        acc = tl.load(PART + offs, mask=ok, other=0.0)
        for s in tl.static_range(1, SK):
            acc = acc + tl.load(PART + s * total + offs, mask=ok, other=0.0)
        tl.store(OUT + offs, acc if F32 else acc.to(tl.bfloat16), mask=ok)

    @triton.jit
    def _b16mm_ks(X, W, OUT, M, x_stride,
                  N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
                  BLOCK_N: tl.constexpr, BK: tl.constexpr, F32: tl.constexpr):
        """``_b16mm`` over all SK slices of one tile, then ``_reduce``'s adds, with no fp32 partials in memory.

        Slice s is ``_b16mm`` program ``pid_s = s``: the same K blocks in order from a zero accumulator, on the same
        tile and warps, so each slice total is the same fp32 word. The totals are then summed as ``_reduce`` sums
        them: total = p0 (taken as is, so a -0.0 stays -0.0), then total + p_s for s = 1 .. SK - 1.
        Ported from MiaAI-Lab's Qwen3.8 Flash Next recipe, patch 0008 ``prompt_mm._b16mm_ks`` (MIT licence)."""

        pid_n = tl.program_id(1)
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        KS: tl.constexpr = K // SK
        NB: tl.constexpr = KS // BK
        acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        for i in range(NB):                       # slice 0
            k0 = i * BK
            x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
            w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        total = acc
        for s in range(1, SK):
            acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
            for i in range(NB):
                k0 = (s * NB + i) * BK
                x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
                w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
                acc = tl.dot(x, tl.trans(w), acc)
            total = total + acc
        out_mask = m_ok[:, None] & n_ok[None, :]
        tl.store(OUT + rm[:, None] * N + rn[None, :], total if F32 else total.to(tl.bfloat16), mask=out_mask)

    @triton.jit
    def _b16mm_pipe(X, W, OUT, M, x_stride,
                    N: tl.constexpr, K: tl.constexpr, SK: tl.constexpr, BM: tl.constexpr,
                    BLOCK_N: tl.constexpr, BK: tl.constexpr, F32: tl.constexpr, NT: tl.constexpr,
                    FLAT: tl.constexpr):
        """``_b16mm_ks``'s bytes on one software-pipelined K loop, the column tiles of a row block side by side.

        ``_b16mm_ks`` runs each slice as its own inner loop, and Triton pipelines only innermost loops, so its loads
        refill every NB blocks (4 on Qwen4's [260, 8192] HC down projection, 10.7 TFLOPS). Here the loop over K is
        innermost: FLAT steps one BK block at a time and closes a slice under an ``if``, and otherwise each step is a
        whole slice of NB unrolled blocks. Either way a slice is the same dots in the same order from a zero
        accumulator. The slice totals start from -0.0, which IEEE addition leaves every value unchanged by, so
        total = p0, then total + p_s as ``_reduce`` adds them. Program ids walk the NT column tiles of one row block
        before the next, so the tiles that read the same x rows run together and share them through L2, where
        ``_b16mm_ks``'s grid reads each x row from DRAM once a column tile."""

        pid = tl.program_id(0)
        pid_n = pid % NT
        rm = (pid // NT) * BM + tl.arange(0, BM)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BK)
        m_ok = rm < M
        n_ok = rn < N
        NB: tl.constexpr = K // SK // BK
        total = tl.full((BM, BLOCK_N), -0.0, dtype=tl.float32)
        if FLAT:
            acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
            for j in range(SK * NB):
                k0 = j * BK
                x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
                w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
                acc = tl.dot(x, tl.trans(w), acc)
                if j % NB == NB - 1:
                    total = total + acc
                    acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
        else:
            for s in range(SK):
                acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
                for i in tl.static_range(NB):
                    k0 = (s * NB + i) * BK
                    x = tl.load(X + rm[:, None] * x_stride + (k0 + rk)[None, :], mask=m_ok[:, None], other=0.0)
                    w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :], mask=n_ok[:, None], other=0.0)
                    acc = tl.dot(x, tl.trans(w), acc)
                total = total + acc
        out_mask = m_ok[:, None] & n_ok[None, :]
        tl.store(OUT + rm[:, None] * N + rn[None, :], total if F32 else total.to(tl.bfloat16), mask=out_mask)


PIPE_ENV = "TENSORFOLD_HC_DOWN_PIPE"


@dataclass(frozen=True)
class Pipe:
    """``_b16mm_pipe``'s launch: none of these change a byte (each output keeps its dot chain and slice adds)."""

    bm: int = 64              # G3's bench pick on Qwen4's [260, 8192], 3.56x the split launches a prompt chunk
    block_n: int = 64
    num_warps: int = 4
    num_stages: int = 4
    flat: bool = True


def pipe_from(value: str) -> Pipe | None:
    """TENSORFOLD_HC_DOWN_PIPE: unset, empty or 0 off; 1 on with ``Pipe()``; or ``BMxBNxWARPSxSTAGES:flat`` (the
    window's bench picks one, e.g. ``64x64x4x4:flat``). Anything else stops the start, the unrolled launches included:
    each pipeline stage holds a whole slice's blocks, past GB10's 101,376 bytes of shared memory on Qwen4's shapes."""

    value = value.strip()
    if value in ("", "0"):
        return None
    if value == "1":
        return Pipe()
    tile, _, mode = value.partition(":")
    parts = tile.split("x")
    if len(parts) != 4 or not all(p.isdecimal() for p in parts) or mode != "flat":
        raise ValueError(f"{PIPE_ENV}: 0, 1 or BMxBNxWARPSxSTAGES:flat, not {value!r}")
    bm, bn, warps, stages = (int(p) for p in parts)
    if bm not in (64, 128) or bn not in (32, 64, 128, 256) or warps not in (4, 8) or not 2 <= stages <= 5:
        raise ValueError(f"{PIPE_ENV}: BM 64 or 128, BN 32-256, 4 or 8 warps, 2-5 stages, not {value!r}")
    return Pipe(bm, bn, warps, stages, True)


PIPE = pipe_from(__import__("os").environ.get(PIPE_ENV, ""))    # read once at import, like qsa.FUSED_FROM


INNER_K_ROWS = 129         # from here ``matmul`` tiles 128 rows, and ``inner_k`` sums the K slices in one launch
INNER_K_BLOCKS = 2          # fewest BK blocks a slice for ``_b16mm_ks``: see ``inner_k_fits``


def inner_k_fits(m: int, k: int, sk: int, bk: int = BK) -> bool:
    """Whether ``_b16mm_ks`` writes ``_b16mm`` + ``_reduce``'s bytes for an [m, k] x at sk slices.

    At one BK block a slice, Triton 3.7 drops the one-trip loop and folds ``total + dot(x, w, 0)`` into
    ``dot(x, w, total)``: the tensor cores then add each slice into the running total in k16 steps, and the bits
    differ (the tiny test checkpoint's [64 or 128, 2048] down projection, SK 32). From two blocks the slice stays a
    loop whose result the add takes, which the fold cannot match (FP4-Local's [324, 10240] has five)."""

    return sk > 1 and m >= INNER_K_ROWS and k // sk // bk >= INNER_K_BLOCKS


def matmul(x: torch.Tensor, b: B16, *, out: torch.Tensor | None = None, f32: bool = False,
           sk: int | None = None, num_warps: int = 4, num_stages: int = 3,
           block_n: int = BN, bk: int = BK, inner_k: bool = False, pipe: Pipe | None = None) -> torch.Tensor:
    """x [M, K] bf16 @ b.T -> [M, N] bf16 (or fp32 sums), K slices summed in slice order.

    ``inner_k``: on the shapes ``inner_k_fits`` accepts, each program sums its tile's slices itself (``_b16mm_ks``),
    the same bits without the [SK, M, N] fp32 partials and the ``_reduce`` launch. ``pipe`` (default ``PIPE``, from
    TENSORFOLD_HC_DOWN_PIPE) runs those shapes on ``_b16mm_pipe`` instead, with the same bits again."""

    if not HAS_TRITON:
        raise RuntimeError("the BF16 matmul needs Triton (the CUDA engine's environment)")
    m, k = x.shape
    if k != b.k or x.stride(1) != 1:
        raise ValueError(f"b16 matmul: x {tuple(x.shape)} does not match K={b.k}")
    if k % bk:
        raise ValueError(f"b16 matmul: K {k} is not a multiple of the K block {bk}")
    sk = int(sk) if sk else split_k(b.n, b.k, bk=bk)
    if out is None:
        out = torch.empty((m, b.n), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    elif out.shape != (m, b.n) or not out.is_contiguous() or (out.dtype == torch.float32) != f32:
        raise ValueError(f"b16 matmul: out {tuple(out.shape)} {out.dtype} must be a contiguous ({m}, {b.n}), "
                         f"dtype matching f32={f32}")
    bm = 128 if m > 128 else 16
    pipe = pipe or PIPE
    if inner_k and inner_k_fits(m, k, sk, bk) and pipe is not None:
        nt = -(-b.n // pipe.block_n)
        _b16mm_pipe[(triton.cdiv(m, pipe.bm) * nt,)](
            x, b.weight, out, m, x.stride(0), N=b.n, K=k, SK=sk, BM=pipe.bm, BLOCK_N=pipe.block_n, BK=bk, F32=f32,
            NT=nt, FLAT=pipe.flat, num_warps=pipe.num_warps, num_stages=pipe.num_stages)
        return out
    if inner_k and inner_k_fits(m, k, sk, bk):
        _b16mm_ks[(triton.cdiv(m, bm), -(-b.n // block_n))](
            x, b.weight, out, m, x.stride(0), N=b.n, K=k, SK=sk, BM=bm, BLOCK_N=block_n, BK=bk, F32=f32,
            num_warps=num_warps, num_stages=num_stages)
        return out
    part = torch.empty((sk, m, b.n), dtype=torch.float32, device=x.device) if sk > 1 else out
    grid = (triton.cdiv(m, bm), -(-b.n // block_n), sk)
    _b16mm[grid](x, b.weight, out, part, m, x.stride(0), N=b.n, K=k, SK=sk, BM=bm,
                 BLOCK_N=block_n, BK=bk, F32=f32, num_warps=num_warps, num_stages=num_stages)
    if sk > 1:
        total = m * b.n
        _reduce[(triton.cdiv(total, 1024),)](part, out, total, SK=sk, BLOCK=1024, F32=f32, num_warps=4)
    return out


def quantize4(w: torch.Tensor, chunk: int = 8192, out: str = "q4"):
    """bf16 (N, K) -> MLX affine 4-bit in groups of 32, for weights that only draft (the MTP head's lm_head copy)."""

    from . import qmm

    n, k = w.shape
    words, scales, biases = [], [], []
    for lo in range(0, n, chunk):
        part = w[lo:lo + chunk].float()
        g = part.reshape(-1, k // GS, GS)
        mn = g.min(dim=-1, keepdim=True).values
        mx = g.max(dim=-1, keepdim=True).values
        s = ((mx - mn) / 15.0).clamp(min=1e-8)
        q = ((g - mn) / s).round().clamp(0, 15).to(torch.uint8).reshape(-1, k)
        packed = (q[:, 1::2] << 4 | q[:, 0::2]).view(torch.uint32)          # (rows, K/8)
        words.append(packed)
        scales.append(s.reshape(-1, k // GS).to(torch.bfloat16))
        biases.append(mn.reshape(-1, k // GS).to(torch.bfloat16))
    return qmm.make_q4(torch.cat(words), torch.cat(scales), torch.cat(biases))


def b16_from_rows(rows: torch.Tensor) -> "_Routed":
    """A [n, k] bf16 matrix with the ``qmm.matmul`` face (a ``kernel`` tag)."""

    b = make_b16(rows)
    return _Routed(b)


class _Routed:
    """A bf16 matrix tagged ``kernel == 'b16'`` so ``forward._mm`` routes it here; ``stack`` joins rows."""

    kernel = "b16"

    def __init__(self, b: B16) -> None:
        self.b = b
        self.n, self.k = b.n, b.k

    @property
    def weight(self) -> torch.Tensor:
        return self.b.weight

    def nbytes(self) -> int:
        return self.b.nbytes()


def stack_b16(parts: list) -> _Routed:
    """Rows of several _Routed of the same K stacked in order (the hyper-connection's down + inject)."""

    rows = [p.b.weight if isinstance(p, _Routed) else p.weight for p in parts]
    return b16_from_rows(torch.cat(rows, dim=0))
