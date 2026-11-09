import sys

from lab.scaling import C1, GRIDS, isoflop_minimum, run_point

sys.stdout.reconfigure(line_buffering=True)


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


# the lowest run of the first budget and its two neighbours, with two more seeds each
runs = [r for r in sweep("budget") if r["name"] in ("G1", "d40h2N2", "G2")] + sweep("budget_seeds")
for seed in (1, 2, 3):
    rows = sorted((r for r in runs if r["point"]["seed"] == seed), key=lambda r: r["parameters"])
    P, D, loss = isoflop_minimum(rows, C1)
    print(f"seed {seed}: G1, d40h2N2, G2 at " + ", ".join(f"{r['held_out']:.4f}" for r in rows)
          + f"; optimum near P {P:,.0f}, {D / P:.1f} tokens a parameter, loss {loss:.3f}")
mean = [{**r, "held_out": sum(s["held_out"] for s in runs if s["name"] == r["name"]) / 3}
        for r in runs if r["point"]["seed"] == 1]
P, D, loss = isoflop_minimum(mean, C1)
print(f"mean of the seeds: optimum near P {P:,.0f}, {D / P:.1f} tokens a parameter, loss {loss:.3f}")
