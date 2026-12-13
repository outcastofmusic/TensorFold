"""Hy4-flash's Engram rows read from the files against the same rows held resident, and what a decode call waits.

For each table: rows from a real prompt's n-grams plus a uniform sample are read by ``RowReader`` (inline, pool and
native paths by count), by a ``RowReader`` with hot rows (twice, so the second read hits), and from a read-only
memory map of the file, the resident reference. Codes and scales must match to the byte, and the decoded fp32 rows
too. Then the decode-call wait: 16 rows a table and call, four tables, as ``Engine._read_engram`` reads them, with
the files' pages dropped (cold), cached (warm), and through the hot rows.

    python tools/hy4_engram_check.py MODEL [--rows 100000] [--calls 300] [--hot-gib 2] > check.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--rows", type=int, default=100000)
    p.add_argument("--calls", type=int, default=300)
    p.add_argument("--hot-gib", type=float, default=2.0)
    a = p.parse_args()

    from safetensors import safe_open
    from tokenizers import Tokenizer

    from tensorfold.families.hy4_flash.config import Config
    from tensorfold.families.hy4_flash.engram import Hasher, RowReader, decode_rows, ngram_tokens

    model = Path(a.model)
    c = Config.read(model)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    text = (Path(__file__).read_text() * 4)[:60000]          # a long real text: this file's own source
    ids = np.asarray(Tokenizer.from_file(str(model / "tokenizer.json")).encode(text).ids, dtype=np.int64)
    grams = ngram_tokens(ids, 0, np.zeros(0, np.int64), c.engram_ngram, c.pad)
    rng = np.random.default_rng(0)
    report: dict = {"model": str(model), "tables": []}
    tables = []
    for j, layer in enumerate(c.engram_layers):
        e = f"model.layers.{layer}.engram_layer."
        with safe_open(str(model / index[e + "lookup_table"]), "np") as f:
            lookup = f.get_tensor(e + "lookup_table").reshape(-1)
        h = Hasher(lookup, c.engram_sizes[j], seed=c.engram_seed, layer_id=layer + 1, ngram=c.engram_ngram,
                   heads=c.engram_heads, pad=c.pad)
        name = e + "multi_head_embedding.embedding"
        path = model / index[name + ".weight"]
        plain = RowReader(path, name, h.rows, c.engram_dim)
        hot = RowReader(path, name, h.rows, c.engram_dim, int(a.hot_gib * (1 << 30)) // len(c.engram_layers))
        resident = np.memmap(path, dtype=np.uint8, mode="r", offset=plain.w0, shape=(h.rows, plain.wrow))
        prompt_rows = h.rows_of(grams)
        sample = np.concatenate([prompt_rows.reshape(-1), rng.integers(0, h.rows, a.rows)])
        checks = {}
        for label, rows in (("decode call", prompt_rows[:1]), ("window", prompt_rows[:32]),
                            ("chunk", prompt_rows[:2048]), ("sample", sample)):
            want = np.asarray(resident[np.asarray(rows).reshape(-1)])
            got, scales = plain.gather(rows)
            hot.gather(rows)
            again, hscales = hot.gather(rows)
            same = bool(np.array_equal(got, want) and np.array_equal(again, want))
            if plain.scales is not None:
                same &= bool(np.array_equal(scales, plain.scales[np.asarray(rows).reshape(-1)])
                             and np.array_equal(hscales, scales))
            same &= bool(np.array_equal(decode_rows(got, scales, c.engram_dim),
                                        decode_rows(again, hscales, c.engram_dim)))
            checks[label] = {"rows": int(np.asarray(rows).size), "equal": same}
        report["tables"].append({"layer": layer, "dtype": plain.dtype, "checks": checks, "hot": hot.stats})
        tables.append((h, plain, hot, path))

    def wait(readers, calls) -> float:
        took = []
        for k in calls:
            g = grams[k:k + 1]
            plans = [(r, h.rows_of(g)) for h, r in readers]
            started = time.perf_counter()
            for r, rows in plans:
                r.advise(rows)
            for r, rows in plans:
                r.gather(rows)
            took.append(time.perf_counter() - started)
        return round(float(np.median(took)) * 1e3, 3), round(float(np.percentile(took, 95)) * 1e3, 3)

    calls = rng.integers(0, len(grams), a.calls)
    for _, _, _, path in tables:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)        # clean pages: no root needed
        os.close(fd)
    report["decode_call_ms"] = {"cold": wait([(h, r) for h, r, _, _ in tables], calls),
                                "warm": wait([(h, r) for h, r, _, _ in tables], calls),
                                "hot": wait([(h, x) for h, _, x, _ in tables], calls)}
    report["note"] = "median, p95 ms for a decode call's four tables (16 rows each)"
    report["equal"] = all(v["equal"] for t in report["tables"] for v in t["checks"].values())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
