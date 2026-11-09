import sys

from lab.scaling import C1, GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
UNIQUE = 3_710_719  # tokens in the training split: past this, a run sees windows it has seen before


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


for budget, name in ((C1, "budget"), (4 * C1, "budget4")):
    rows = sweep(name)
    print(f"the budget: {budget:.3e} FLOPs")
    print(f"{'model':9s}{'tokens':>12s}{'epochs':>8s}" f"{'training':>10s}{'held-out':>10s}{'gap':>8s}")
    for r in rows:
        print(f"{r['name']:9s}{r['tokens_seen']:12,}{r['tokens_seen'] / UNIQUE:8.2f}{r['train']:10.4f}"
              f"{r['held_out']:10.4f}{r['held_out'] - r['train']:8.4f}")
