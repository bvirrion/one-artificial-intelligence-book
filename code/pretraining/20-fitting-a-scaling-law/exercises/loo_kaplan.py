"""Exercise 4: leave-one-run-out errors of Kaplan's form, run by run, beside the floor form's."""
from lab.scaling import fit_best, pool

rows = pool()
for i, r in enumerate(rows):
    rest = rows[:i] + rows[i + 1:]
    k = fit_best(rest, "kaplan").predict(r["parameters"], r["tokens_seen"]) - r["held_out"]
    h = fit_best(rest).predict(r["parameters"], r["tokens_seen"]) - r["held_out"]
    print(f"{r['name']:8s}{r['tokens_seen']:12,}  kaplan {k:+.4f}  floor {h:+.4f}")
