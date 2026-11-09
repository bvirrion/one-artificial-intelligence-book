import sys

from lab.scaling import C1, GRIDS, isoflop_minimum, run_point

sys.stdout.reconfigure(line_buffering=True)


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


own = {r["name"]: r for r in sweep("budget")}
long = sweep("budget4")
# the first budget's split read off the 4x runs: each scored at the tokens the first budget gives it, a quarter of
# the way through a schedule four times too long for it, its learning rate still near the peak
read = [{**r, "held_out": r["curve"][str(own[r["name"]]["tokens_seen"])]} for r in long]
print(f"{'model':9s}{'tokens':>11s}{'own':>9s}{'read':>9s}{'error':>8s}")
for r in read:
    print(f"{r['name']:9s}{own[r['name']]['tokens_seen']:11,}{own[r['name']]['held_out']:9.4f}"
          f"{r['held_out']:9.4f}{r['held_out'] - own[r['name']]['held_out']:+8.4f}")
for label, rows in (("own schedules", [own[r["name"]] for r in long]), ("read off the 4x runs", read)):
    P, D, loss = isoflop_minimum(rows, C1)
    print(f"{label}: optimum near P {P:,.0f} on D {D:,.0f}, loss {loss:.3f}")
