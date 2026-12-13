"""Time Qwen4's prompt indexer (qsa_scores.cu, then the select) per 256-row attention block, unfused against fused
(TENSORFOLD_QSA_FUSED_TOPK), at the given context depths, checking the two lists are the same bytes first. Prints ms
a block and ms a 2,048-row chunk across the model's attention layers, so a window can read where the fusion pays.

    python tools/bench_qsa_select.py [--ends 8192,32768,65536,131072,262144] [--layers 10] [--reps 20]
"""

from __future__ import annotations

import argparse

import torch

from tensorfold.families.qwen4_exp.cuda import attention as att
from tensorfold.families.qwen4_exp.cuda import qsa
from tensorfold.families.qwen4_exp.cuda.state import ATT_ROWS

RATIO, BUDGET, HI, DI = 4, 2048, 4, 128


def timed(fn, reps: int) -> float:
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ends", default="8192,32768,65536,131072,262144")
    ap.add_argument("--layers", type=int, default=10, help="attention layers a prompt chunk runs (Qwen4-35B-A3B: 10)")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    rows, dev = ATT_ROWS, "cuda"
    print(f"{'keys':>8} {'blocks':>7} {'unfused ms':>11} {'fused ms':>9} {'ratio':>6} "
          f"{'chunk ms saved':>15}  (per {rows}-row block; chunk: {args.chunk} rows x {args.layers} layers)")
    for end in (int(v) for v in args.ends.split(",")):
        cap = end + 7
        blocks = -(-end // RATIO)
        g = torch.Generator(device=dev).manual_seed(end)
        pooled = (torch.randn((-(-cap // RATIO), DI), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        iq = (torch.randn((rows, HI, DI), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        pos = torch.tensor([end - rows], dtype=torch.int32, device=dev)
        times, lists = [], []
        for on in (0, 1):
            qsa.FUSED_FROM = on                   # 1: every launch fuses, so short depths are timed too
            sc = att.AttnScratch(rows, 16, 256, cap, dev, budget=BUDGET, ratio=RATIO, fast=True)
            run = lambda sc=sc: att.qsa_rows(iq, pooled, pos, sc, rows, context=end)   # noqa: E731
            run()
            torch.cuda.synchronize()
            lists.append(torch.cat([sc.ids.view(-1), sc.nk, sc.sparse]).clone())
            times.append(timed(run, args.reps))
        if not torch.equal(lists[0], lists[1]):
            raise SystemExit(f"{end} keys: the fused lists differ from the unfused ones")
        saved = (times[0] - times[1]) * args.chunk / rows * args.layers
        print(f"{end:>8} {blocks:>7} {times[0]:>11.3f} {times[1]:>9.3f} {times[0] / times[1]:>6.2f} {saved:>15.1f}")


if __name__ == "__main__":
    main()
