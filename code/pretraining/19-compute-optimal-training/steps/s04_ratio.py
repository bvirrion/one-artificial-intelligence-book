import sys

from lab.scaling import C1, GRIDS, isoflop_minimum, run_point

sys.stdout.reconfigure(line_buffering=True)


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


for budget, name in ((C1, "budget"), (4 * C1, "budget4")):
    rows = sweep(name)
    P, D, loss = isoflop_minimum(rows, budget)
    print(f"{budget:.3e} FLOPs: optimum near P {P:,.0f} on D {D:,.0f}, {D / P:.1f} tokens a parameter, "
          f"loss {loss:.3f}")
    for r in rows:
        print(f"  {r['name']:9s}{r['tokens_seen'] / r['parameters']:7.1f} tokens a parameter, "
              f"{r['held_out'] - loss:+.4f} from the optimum")
