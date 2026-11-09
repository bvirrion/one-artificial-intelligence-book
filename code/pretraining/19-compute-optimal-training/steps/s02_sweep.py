import sys

from lab.scaling import C1, GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
print(f"the budget: {C1:.3e} FLOPs, what G3 spends on 1,048,576 tokens")
print(f"{'model':9s}{'parameters':>12s}{'tokens':>12s}{'tokens/param':>14s}{'held-out':>10s}")
rows = [run_point(p) for p in GRIDS["budget"]]  # seven runs of about 40 s, each trained once and then cached
for r in rows:
    print(f"{r['name']:9s}{r['parameters']:12,}{r['tokens_seen']:12,}{r['tokens_seen'] / r['parameters']:14.1f}"
          f"{r['held_out']:10.4f}")
best = min(rows, key=lambda r: r["held_out"])
print(f"lowest: {best['name']}, {best['parameters']:,} parameters on {best['tokens_seen']:,} tokens")
