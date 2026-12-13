"""One Hy4-flash MoE layer's EXL3 routed experts on a 2,048-row prompt chunk, at three window sizes (GPU, synthetic).

512 is Hy4's call today (full scratch layout, the chunk's fp32 slots allocated around it); 1024 and 2048 take the
fitted scratch (``Scratch(unstaged_rows=32)``, ``TF_HY4_EXL3_WINDOW``). The layer is 512 random experts of
1,536 <-> 1,536 at 3.5 bits (56 int16 a tile, mul1), 1.59 GB of trellis, routed top 16 uniformly and with a skew
(weights U(0,1)^6). Each setting runs ``--reps`` times after one warm-up, timed with CUDA events. Prints one JSON line a
(routing, window): median and spread in ms, the trellis bytes a chunk reads at least (once a window), whether its
slots equal the 512-row windows' bit for bit, and the scratch bytes.

usage: python tools/exl3_window_bench.py [--reps 9] [--rows 2048]
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from tensorfold.cuda.exl3 import experts

D = I = 1536
E, SLOTS, WORDS, LIMIT = 512, 16, 56, 7.0


def layer(seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mats = {p: [] for p in ("gate", "up", "down")}
    for _ in range(E):
        for p, (k, n) in (("gate", (D, I)), ("up", (D, I)), ("down", (I, D))):
            t = torch.randint(-32768, 32768, (k // 16, n // 16, WORDS), dtype=torch.int32, device="cuda",
                              generator=g).to(torch.int16)
            sign = torch.randint(0, 2, (n,), device="cuda", generator=g).float() * 2 - 1
            suh = (torch.randint(0, 2, (k,), device="cuda", generator=g).float() * 2 - 1).half() / 40
            mats[p].append((t, suh, (sign * 0.5).half()))
    return experts.prepare(mats["gate"], mats["up"], mats["down"], "mul1")


def inputs(rows: int, skew: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn((rows, D), generator=g) * 0.5).to(torch.bfloat16).cuda()
    w = torch.rand((E,), generator=g) ** skew
    pick = torch.stack([torch.multinomial(w, SLOTS, generator=g) for _ in range(rows)]).to(torch.int32).cuda()
    return x, pick


def call(ex, x, pick, window: int, scratch):
    """Hy4's ``_exl3_experts`` at ``window``: one launch on the fitted scratch when the chunk fits, else windows."""

    rows = x.shape[0]
    if window > 512 and rows <= window:
        return experts.routed(x, pick, None, ex, scratch, None, rows, LIMIT, experts.ACT_BF16, prompt=True)
    y = torch.empty((rows * SLOTS, D), dtype=torch.float32, device="cuda")
    for a in range(0, rows, window):
        r = min(window, rows - a)
        experts.routed(x[a:a + r], pick[a:a + r], None, ex, scratch, None, r, LIMIT, experts.ACT_BF16, prompt=True,
                       y=y[a * SLOTS:(a + r) * SLOTS])
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--rows", type=int, default=2048)
    a = ap.parse_args()
    ex = layer()
    trellis = int(ex.trellis_bytes.sum())
    for skew in (0, 6):
        x, pick = inputs(a.rows, skew)
        base = None
        for window in (512, 1024, 2048):
            s = experts.Scratch(ex, window, SLOTS, unstaged_rows=32 if window > 512 else None)
            y = call(ex, x, pick, window, s).clone()
            base = y if base is None else base
            same = torch.equal(y.view(torch.int32), base.view(torch.int32))
            ms = []
            for _ in range(a.reps):
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0.record()
                call(ex, x, pick, window, s)
                t1.record()
                torch.cuda.synchronize()
                ms.append(t0.elapsed_time(t1))
            reads = -(-a.rows // window)
            print(json.dumps({"routing": "uniform" if skew == 0 else f"U^{skew}", "rows": a.rows, "window": window,
                              "ms_median": round(statistics.median(ms), 3), "ms_min": round(min(ms), 3),
                              "ms_max": round(max(ms), 3), "trellis_gb_min": round(reads * trellis / 1e9, 3),
                              "same_bits_as_512": same, "scratch_mb": round(s.nbytes() / 1e6, 1)}), flush=True)
            del s
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
