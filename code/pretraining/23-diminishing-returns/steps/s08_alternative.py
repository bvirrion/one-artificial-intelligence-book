import math
from dataclasses import replace

from lab.scaling import CHANGES, GRIDS, LADDER, bootstrap_law, budget_of, marginal_value, pool, run_change, run_point

plain = run_point(LADDER[2])  # G4 on 4,194,304 tokens: the largest run with every change of ch. 21 measured on it
rows = pool() + [run_point(p) for p in GRIDS["next"]]
C = budget_of(plain)
value = {form: marginal_value(bootstrap_law(rows, form, n=200, seed=0), [C, 2 * C]) for form in ("hoffmann", "kaplan")}
per = {form: v[0]["gain"] for form, v in value.items()}
other = {name: run_change(recipe(LADDER[2]), model) for name, (model, recipe) in CHANGES.items()}
other["shape d112h8N2"] = run_point(GRIDS["shapes"][3])
for lr in (2e-3, 8e-3):
    other[f"peak {lr:g}"] = run_point(replace(LADDER[2], peak=lr))
other["twice the tokens"] = run_point(GRIDS["longer"][1])
print(f"G4 on 4,194,304 tokens: {plain['held_out']:.4f} at C = {C:.3g}; a doubling of C on the "
      f"optimal path buys {per['hoffmann']:.3f} (floor form) or {per['kaplan']:.3f} (Kaplan's)")
print(f"the best loss at 2C: {value['hoffmann'][1]['loss']:.3f} (floor form) or {value['kaplan'][1]['loss']:.3f}"
      f" (Kaplan's); G4 on twice the tokens, at 2C: {other['twice the tokens']['held_out']:.3f}")
print(f"{'change':18s}{'held-out':>9s}{'gain':>8s}{'compute':>9s}{'net doublings':>16s}")
for name, r in sorted(other.items(), key=lambda kv: kv[1]["held_out"]):
    gain, cost = plain["held_out"] - r["held_out"], math.log2(budget_of(r) / budget_of(plain))
    net = [gain / per[f] - cost for f in ("hoffmann", "kaplan")]
    print(f"{name:18s}{r['held_out']:9.4f}{gain:+8.3f}{2**cost:8.2f}x{net[0]:+8.2f} to {net[1]:+.2f}")
print("net doublings: the gain counted in doublings of compute under each form, less the doublings it spends")
