"""Time Qwen4 round 2's exact prompt kernels on C1's shapes and pick each one's fastest launch that keeps the bytes.

    python tools/bench_r2_prefill.py [--rows 4096,16384] [--env OUT]

The HC down projection ([260, 8192] and [256, 8192]): ``_b16mm_ks`` (today) against every ``bf16.Pipe`` in
``PIPES``. Block FP8's dense linears (C1's five shapes, weighted by their calls a 40-layer chunk): the 64x64 tile
against ``linear.TILES``. Any launch whose bytes differ from the old kernel's is dropped. ``--env`` writes
``TENSORFOLD_HC_DOWN_PIPE=...`` and ``TENSORFOLD_QMMF_TILE=...`` for the window's flag-on arms, each the launch with the
least time summed over the rows asked, or 0 when nothing beats today's kernel.
"""

from __future__ import annotations

import argparse
import sys

import torch
from triton.runtime.errors import OutOfResources

from tensorfold.cuda.kernels import qmm
from tensorfold.cuda.nvfp4 import linear
from tensorfold.cuda.nvfp4.linear import Fp8BlockLinear
from tensorfold.families.qwen4_exp.cuda import bf16

PIPES = [bf16.Pipe(bm, bn, warps, stages, True)       # flat only: see bf16.pipe_from
         for bm, bn, warps, stages in ((128, 64, 4, 3), (128, 64, 8, 3), (128, 64, 4, 4), (64, 64, 4, 4),
                                       (128, 128, 8, 3), (64, 128, 4, 3), (128, 32, 4, 4), (128, 256, 8, 2))]
HC = [(260, 8192, 30), (256, 8192, 10)]          # (n, k, calls a chunk); the split between the two is a guess
DENSE = [(12288, 2048, 30), (9856, 2048, 10), (2048, 4096, 40), (1024, 2048, 40), (2048, 512, 40)]


def spec(p: bf16.Pipe) -> str:
    return f"{p.bm}x{p.block_n}x{p.num_warps}x{p.num_stages}{':flat' if p.flat else ''}"


def timed(fn, reps: int = 20) -> float:
    """Median ms of ``reps`` calls after 3 warm-ups."""

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def bench_hc(rows_list: list[int]) -> str:
    totals: dict[str, float] = {}
    bad: set[str] = set()
    print("HC down projection, ms a call (ms a chunk with the calls weighted):")
    for rows in rows_list:
        for n, k, calls in HC:
            g = torch.Generator(device="cuda").manual_seed(n + rows)
            x = (torch.randn((rows, k), generator=g, device="cuda")).to(torch.bfloat16)
            b = bf16.B16((torch.randn((n, k), generator=g, device="cuda") * 0.02).to(torch.bfloat16), n, k)
            out = torch.empty((rows, n), dtype=torch.float32, device="cuda")
            ref = bf16.matmul(x, b, f32=True, inner_k=True, out=out.clone(), pipe=None)
            t0 = timed(lambda: bf16.matmul(x, b, f32=True, inner_k=True, out=out, pipe=None))
            flops = 2 * rows * n * k / t0 / 1e9
            print(f"  rows {rows} [{n}, {k}] _b16mm_ks {t0:.3f} ms ({flops:.1f} TFLOPS)")
            totals["0"] = totals.get("0", 0.0) + t0 * calls
            for p in PIPES:
                s = spec(p)
                try:
                    got = bf16.matmul(x, b, f32=True, inner_k=True, out=out.clone(), pipe=p)
                    t = timed(lambda: bf16.matmul(x, b, f32=True, inner_k=True, out=out, pipe=p))
                except (OutOfResources, RuntimeError) as e:     # a launch that does not fit (shared memory) drops out
                    print(f"    {s:>18}: failed {type(e).__name__}: {str(e).splitlines()[0][:100]}")
                    bad.add(s)
                    continue
                ok = same(ref, got)
                if not ok:
                    bad.add(s)
                totals[s] = totals.get(s, 0.0) + t * calls
                print(f"    {s:>18}: {t:.3f} ms, {t0 / t:.2f}x{'' if ok else '  BYTES DIFFER'}")
    best = min((s for s in totals if s not in bad), key=totals.get)
    print("  weighted ms a chunk: " + ", ".join(f"{s} {v:.1f}" for s, v in sorted(totals.items(), key=lambda i: i[1])
                                                if s not in bad))
    print(f"  pick: {best}" + (f" ({totals['0'] / totals[best]:.2f}x)" if best != "0" else ""))
    return best


def bench_dense(rows_list: list[int]) -> str:
    """The best tile for one-slice shapes and for split shapes, each from its own shapes' weighted sums."""

    totals: dict[tuple[bool, int], float] = {}
    bad: set[tuple[bool, int]] = set()
    print("block FP8 dense linears, ms a call:")
    for rows in rows_list:
        for n, k, calls in DENSE:
            split = qmm.split_k(n, k) > 1
            gen = torch.Generator().manual_seed(n + k)
            w = torch.randint(0, 256, (n, k), generator=gen, dtype=torch.uint8)
            w[(w & 0x7F) >= 0x70] = 0x30
            scale_inv = torch.rand((-(-n // 128), k // 128), generator=gen) * 0.02 + 0.004
            lin = Fp8BlockLinear.from_checkpoint(w.cuda().view(torch.float8_e4m3fn), scale_inv.cuda())
            x = (torch.randn((rows, k), generator=gen) * 0.6).to(torch.bfloat16).cuda()
            out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")

            def run(tile):
                return linear._matmul(linear.FP8G, lin.w8, lin.bs, 1.0, n, k, lin.npad, x, out, tile=(tile, tile))

            ref = run(0).clone()
            line = []
            for tile in [0, *sorted(linear.TILES)]:
                key = (split, tile)
                try:
                    got = run(tile).clone()
                    t = timed(lambda: run(tile))
                except RuntimeError as e:   # a tile that does not fit this GPU (shared memory) drops out
                    line.append(f"{tile}: failed {type(e).__name__}")
                    bad.add(key)
                    continue
                ok = same(ref, got)
                if not ok:
                    bad.add(key)
                totals[key] = totals.get(key, 0.0) + t * calls
                line.append(f"{tile}: {t:.3f} ({2 * rows * n * k / t / 1e9:.0f} TF){'' if ok else ' DIFFER'}")
            print(f"  rows {rows} [{n}, {k}] SK {qmm.split_k(n, k)} x{calls}: " + "; ".join(line))
    picks = []
    for split in (False, True):
        mine = {t: v for (s, t), v in totals.items() if s == split and (s, t) not in bad}
        best = min(mine, key=mine.get)
        print(f"  {'split' if split else 'one-slice'} shapes, weighted ms a chunk: "
              + ", ".join(f"tile {t} {v:.1f}" for t, v in sorted(mine.items(), key=lambda i: i[1]))
              + (f"; pick {best} ({mine[0] / mine[best]:.2f}x)" if best else "; pick 0"))
        picks.append(str(best))
    return ",".join(picks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="4096,16384")
    ap.add_argument("--env", default=None, help="write the picks as KEY=VALUE lines here")
    ap.add_argument("--only", choices=("hc", "dense"), default=None)
    a = ap.parse_args()
    rows = [int(r) for r in a.rows.split(",")]
    if bf16.PIPE is not None or any(linear.TILE):
        print("unset TENSORFOLD_HC_DOWN_PIPE and TENSORFOLD_QMMF_TILE: the baseline must be today's kernels")
        return 2
    hc = bench_hc(rows) if a.only in (None, "hc") else "0"
    tile = bench_dense(rows) if a.only in (None, "dense") else "0"
    if a.env:
        with open(a.env, "w") as f:
            f.write(f"TENSORFOLD_HC_DOWN_PIPE={hc}\nTENSORFOLD_QMMF_TILE={tile}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
