"""Every rank prints a line per step to its own file. What one line costs here, and what the lines cost at a thousand
workers, by arithmetic."""
import os
import tempfile
import time

from ranks import run

folder = tempfile.TemporaryDirectory()


def hook(rank, step, info, group):
    began = time.perf_counter()
    with open(f"{folder.name}/rank{rank}.log", "a") as f:
        print(f"rank {rank} step {step} loss {info['loss']:.4f} forward {info['forward'] * 1000:.2f} ms", file=f)
    COST.append(time.perf_counter() - began)


def finish(rank, group, tracer):
    step = sum(e["dur"] for e in tracer.events) / 1e6 / (len(tracer.events) / 5)
    return sorted(COST)[len(COST) // 2], step, os.path.getsize(f"{folder.name}/rank{rank}.log")


COST = []
result = run(29940, steps=200, hook=hook, finish=finish)
cost, step, size = result[0]
per_line = size / 200
print(f"one line: {per_line:.0f} bytes, {cost * 1e6:.0f} us to write; a step takes {step * 1000:.1f} ms")
per_day = 86400 / 0.210 * 1000 * per_line  # a thousand workers, a step every 210 ms
print(f"at 1,000 workers and 210 ms a step: {per_day / 1e9:.1f} GB a day, for one line per worker per step")
folder.cleanup()
