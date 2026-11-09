import sys
import time
from contextlib import contextmanager

sys.stdout.reconfigure(line_buffering=True)
BUDGET = []


@contextmanager
def stage(name, bytes_in):
    """Time a block of work, and keep the bytes it took in and gave out."""
    record = {"stage": name, "in": bytes_in, "out": 0}
    start = time.perf_counter()
    yield record
    record["seconds"] = time.perf_counter() - start
    BUDGET.append(record)


def report():
    total = sum(r["seconds"] for r in BUDGET) or 1.0
    print(f"{'stage':<10}{'seconds':>9}{'share':>8}{'MB in':>9}{'MB out':>9}")
    for r in BUDGET:
        share = r["seconds"] / total
        print(f"{r['stage']:<10}{r['seconds']:9.2f}{share:8.1%}{r['in'] / 1e6:9.2f}{r['out'] / 1e6:9.2f}")


for name in ("fetch", "extract", "filter", "dedup", "tokenise", "shard", "train", "evaluate", "save"):
    with stage(name, 0):
        pass
report()
