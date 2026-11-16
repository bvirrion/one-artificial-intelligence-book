"""Measured data for chapter 15's search-time chart: recall at 50 and milliseconds per query
of the corrected towers' item index, exact, IVF at several cells read and HNSW at several beams.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load. Run from the chapter directory:
    OMP_NUM_THREADS=1 nice -n 19 ../../../.venv/bin/python figures/bench_search.py
Writes figdata/production-ml/15-two-tower-retrieval/measured_{exact,ivf,hnsw}.csv and their .meta files.
"""
import csv
import os
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
SRC = (HERE / "steps" / "s07_index.py").read_text(encoding="utf8")
ns: dict = {}
exec(compile(SRC[:SRC.index("model = fit(in_batch_logq)")], "s07_index.py", "exec"), ns)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q, V = ns["vectors"](ns["fit"](ns["in_batch_logq"]))
    held, search = ns["held"], ns["search"]
    exact, _ = search(ns["ExactIndex"]().build(V), q)
    rows: dict = {"exact": [], "ivf": [], "hnsw": []}

    def measure(family, setting, index):
        best = None
        for _ in range(3):  # the fastest of three passes over the 4,061 test users
            top, ms = search(index, q)
            best = ms if best is None else min(best, ms)
        overlap = np.mean([len(set(a) & set(b)) / 50 for a, b in zip(top, exact, strict=True)])
        rows[family].append([setting, f"{ns['recall_at_k'](top, held, 50).mean():.4f}", f"{overlap:.3f}",
                     f"{best:.4f}"])

    measure("exact", 0, ns["ExactIndex"]().build(V))
    for nprobe in (1, 2, 4, 8, 16):
        measure("ivf", nprobe, ns["IVFIndex"](nlist=40, nprobe=nprobe).build(V))
    index = ns["HNSWIndex"](M=16).build(V)
    for ef in (50, 100, 200, 400):
        index.ef_search = ef
        measure("hnsw", ef, index)
    import torch
    meta = (f"machine {platform.machine()}; {os.cpu_count()} logical cores, one thread per process "
        f"(OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}); laptop under WSL2; "
        f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}; "
        f"measured {time.strftime('%Y-%m-%d')}; 2,000 items, 4,061 queries, best of three passes")
    for family, table in rows.items():
        with (OUT / f"measured_{family}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["setting", "recall", "overlap", "ms"])
            w.writerows(table)
        (OUT / f"measured_{family}.meta").write_text(meta + f"; {family}: setting is "
                                                     + {"exact": "unused", "ivf": "cells read of 40",
                                                        "hnsw": "the beam, ef_search"}[family] + "\n",
                                                     encoding="utf8")


if __name__ == "__main__":
    main()
