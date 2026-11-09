"""Exercise 5: each form fitted to the grid without its last run, G4 on 4,194,304 tokens, and asked to predict it."""
from lab.scaling import GRIDS, fit_law, run_point

rows = [run_point(p) for name in ("core", "extra") for p in GRIDS[name] if p.seed == 1 and p.batch == 16]
target = next(r for r in rows if r["name"] == "G4" and r["tokens_seen"] == 2**22)
rest = [r for r in rows if r is not target]
print(f"G4 at {target['tokens_seen']:,} tokens: measured {target['held_out']:.4f}")
for form in ("line", "kaplan", "hoffmann"):
    law = fit_law(rest, form)
    guess = law.predict(target["parameters"], target["tokens_seen"])
    print(f"{form:9s} fitted on {len(rest)} runs (rmse {law.rmse:.4f}): predicts {guess:.4f}, "
          f"error {guess - target['held_out']:+.4f}")
