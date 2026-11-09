"""Weekend problem: stop or scale. G4 on 8,388,608 tokens, seen from half-way; the final loss is printed last."""
from lab.scaling import GRIDS, bootstrap_law, budget_of, marginal_value, pool, project_final, run_point

run, same_length = run_point(GRIDS["longer"][1]), run_point(GRIDS["longer"][0])  # G4 and G3, 8,388,608 tokens
half = {t: v for t, v in run["curve"].items() if int(t) <= run["tokens_seen"] // 2}
print("G4's in-run scores: " + ", ".join(f"{t:,} {half[str(t)]:.4f}" for t in sorted(map(int, half))))
for name, ref in (("G3 on 8,388,608 tokens", same_length), ("G1 on 4,194,304 tokens", run_point(GRIDS["core"][2]))):
    print(f"projected with {name} as the reference: {project_final(half, run['tokens_seen'], ref):.4f}")
rows = pool() + [run_point(p) for p in GRIDS["next"]]
C = budget_of(run)
for form in ("hoffmann", "kaplan"):
    m = marginal_value(bootstrap_law(rows, form, n=200, seed=0), [C / 2])[0]
    print(f"{form}: the optimal loss at C/2 = {C / 2:.3g} is {m['loss']:.3f}; doubling it buys {m['gain']:.3f} "
          f"({m['low']:.3f} to {m['high']:.3f})")
print(f"the run's final held-out loss: {run['held_out']:.4f}")
