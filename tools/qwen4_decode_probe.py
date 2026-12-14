"""Qwen4 decode probe in one process (no server, no CUDA graphs), at the routed k the environment serves.

    python tools/qwen4_decode_probe.py profile MODEL OUT.json
    python tools/qwen4_decode_probe.py picks MODEL REF.npz OUT.json

profile: prefills 600 tokens, then times eager decode windows of 1 row (a serial step) and 5 rows (a verify of four
drafts, the k=16 code rounds' mean of 4.8 rows), the median of 10 each, and profiles one of each with torch.profiler:
the top 30 CUDA kernels by total time, and their share by kernel-name category (experts, attention, DeltaNet,
hyper-connections, linears, other). Ported from hy4_probe.py's --profile-decode.

picks: teacher-forces the reference's prompts (tools/qwen4_golden.py ref, its ids) in 16-row windows and reads each
layer's router logits after its call. For each gate mass p in MASSES it reports the mean picks a row keeps under
TENSORFOLD_MOE_TOPK_MASS=p (the fewest top picks whose softmax mass reaches p, at most the served k), overall and by
prompt. The routing itself stays the served one, so one pass prices every p.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

MASSES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
CATEGORIES = (                     # first match wins, on the lower-cased kernel name
    ("experts", ("expert", "grouped", "swiglu", "plan")),
    ("attention", ("attn", "qsa", "flash", "_chunks", "_select", "_merge", "index", "rope", "kv")),
    ("deltanet", ("gdn", "chain", "delta", "conv", "recur")),
    ("hc", ("hc_", "_hc", "write_norm", "writeback", "upmix", "streams", "readout")),
    ("linears", ("qmm", "gemm", "mm", "linear", "router", "fp8", "nvfp4")),
)


def _engine(model: str, capacity: int):
    from tensorfold.families.qwen4_exp.cuda.decode import Engine
    from tensorfold.families.qwen4_exp.cuda.weights import load

    w = load(model, mtp=False, draft_vocab=None)
    return w, Engine(w, capacity=capacity, max_rows=16, prefill_rows=16, graphs=False, kv_dtype="bf16")


def _fill(w, e, ids) -> None:
    from tensorfold.families.qwen4_exp.cuda.forward import commit, forward

    for s in range(0, len(ids), 16):
        chunk = ids[s:s + 16]
        forward(w, e.st, e.buf, chunk, logits=False)
        commit(w, e.st, e.buf, len(chunk), len(chunk))


def category(name: str) -> str:
    low = name.lower()
    return next((c for c, keys in CATEGORIES if any(k in low for k in keys)), "other")


def profile(model: str, out: str) -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile as torch_profile

    from tensorfold.families.qwen4_exp.cuda.forward import forward

    w, e = _engine(model, 1024)
    report = {"top_k": w.cfg.top_k, "mtp_top_k": w.cfg.mtp_top_k, "decode_top_k": w.cfg.decode_top_k}
    with torch.no_grad():
        _fill(w, e, list(range(1000, 1600)))
        for rows in (1, 5):
            tokens = list(range(2000, 2000 + rows))
            for _ in range(3):
                forward(w, e.st, e.buf, tokens)
            torch.cuda.synchronize()
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                forward(w, e.st, e.buf, tokens)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - t0))
            with torch_profile(activities=[ProfilerActivity.CUDA]) as prof:
                forward(w, e.st, e.buf, tokens)
                torch.cuda.synchronize()
            events = [ev for ev in prof.key_averages() if ev.device_time_total > 0]
            total = sum(ev.device_time_total for ev in events)
            shares: dict[str, float] = {}
            for ev in events:
                shares[category(ev.key)] = shares.get(category(ev.key), 0.0) + ev.device_time_total
            report[f"rows{rows}"] = {
                "eager_ms": round(statistics.median(times), 2),
                "gpu_ms": round(total / 1000, 2),
                "share": {k: round(v / total, 3) for k, v in sorted(shares.items(), key=lambda kv: -kv[1])},
                "table": prof.key_averages().table(sort_by="cuda_time_total", row_limit=30),
            }
            r = report[f"rows{rows}"]
            print(f"{rows} rows: eager {r['eager_ms']} ms, kernels {r['gpu_ms']} ms; "
                  + ", ".join(f"{k} {v:.0%}" for k, v in r["share"].items()), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))


def picks(model: str, ref: str, out: str) -> None:
    import numpy as np
    import torch

    from tensorfold.families.qwen4_exp.cuda import forward as fwd

    z = np.load(ref)
    longest = max(len(z[f"{n}.ids"]) for n in z["names"])
    w, e = _engine(model, longest + 64)
    k, experts = w.cfg.top_k, w.cfg.experts
    masses = torch.tensor(MASSES, device=w.device, dtype=torch.float64)
    sums = {}                                   # prompt name -> [row-layers, kept picks summed for each mass]
    current = {"name": None}
    inner = fwd.moe_block

    def counted(layer, w_, b, R, **kw):
        result = inner(layer, w_, b, R, **kw)
        p = torch.softmax(b.moe.logits[:R, :experts].double(), -1).sort(-1, descending=True).values[:, :k]
        before = p.cumsum(-1) - p               # the mass ranked above each pick
        kept = (before[:, :, None] < masses).sum(1).clamp(min=1)       # [R, masses]; pick 0 is always kept
        acc = sums.setdefault(current["name"], [0, torch.zeros(len(MASSES), dtype=torch.float64, device=w.device)])
        acc[0] += R
        acc[1] += kept.sum(0)
        return result

    fwd.moe_block = counted
    try:
        with torch.no_grad():
            for name in z["names"]:
                current["name"] = str(name)
                e.reset()
                _fill(w, e, z[f"{name}.ids"].tolist())
    finally:
        fwd.moe_block = inner
    rows = sum(v[0] for v in sums.values())
    total = sum(v[1] for v in sums.values()) / rows
    report = {"served_k": k, "masses": list(MASSES), "row_layers": rows,
              "mean_picks": {f"{m:g}": round(float(t), 2) for m, t in zip(MASSES, total)},
              "by_prompt": {n: {f"{m:g}": round(float(t), 2) for m, t in zip(MASSES, v[1] / v[0])}
                            for n, v in sums.items()}}
    print(json.dumps(report["mean_picks"]), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("profile")
    a.add_argument("model")
    a.add_argument("out")
    b = sub.add_parser("picks")
    b.add_argument("model")
    b.add_argument("ref")
    b.add_argument("out")
    args = p.parse_args(argv)
    if args.cmd == "profile":
        profile(args.model, args.out)
    else:
        picks(args.model, args.ref, args.out)


if __name__ == "__main__":
    main()
