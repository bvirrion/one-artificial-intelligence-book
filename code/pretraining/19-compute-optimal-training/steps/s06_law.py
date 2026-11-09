import sys

from lab.scaling import C1, GRIDS, compute_optimal, fit_law, isoflop_minimum, run_point

sys.stdout.reconfigure(line_buffering=True)


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


# the laws of ch. 18, fitted to its eight runs past 262,144 tokens; none of this chapter's runs is among them
grid = [r for r in sweep("core") + sweep("extra") if r["point"]["seed"] == 1 and r["tokens_seen"] > 2**18]
laws = {form: fit_law(grid, form) for form in ("kaplan", "hoffmann", "line")}
for budget, name in ((C1, "budget"), (4 * C1, "budget4")):
    P, D, loss = isoflop_minimum(sweep(name), budget)
    print(f"{budget:.3e} FLOPs, measured: P {P:9,.0f} on D {D:11,.0f}, {D / P:5.1f} tokens a parameter, "
          f"loss {loss:.3f}")
    for form, law in laws.items():
        try:
            Pf, Df = compute_optimal(law, budget)  # under C = 6PD, the law's own count of operations
        except ValueError as e:
            print(f"  {form:9s}{e}")
            continue
        print(f"  {form:9s}P {Pf:9,.0f} on D {Df:11,.0f}, {Df / Pf:5.1f} tokens a parameter, "
              f"loss {law.predict(Pf, Df):.3f}; P {Pf / P - 1:+.0%}")
