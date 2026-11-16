"""Equal opportunity for the fraud model: the same FPR in both regions."""
from fairkit import FINE, best, fit, per_region, region, table, val, y

p = fit()
t = best(p)
table(f"one threshold {t}", p >= t)
# A keeps the cost-optimal threshold; B takes the threshold whose validation FPR is closest
fpr_a = (p >= t)[val & (region == "A") & ~y].mean()
good_b = val & (region == "B") & ~y
g = float(min(FINE, key=lambda g: abs((p >= g)[good_b].mean() - fpr_a)))
table(f"equal FPR: A {t}, B {g}", per_region(p, {"A": t, "B": g}))
print(f"validation FPR: A {fpr_a:.3%}, B {(p >= g)[good_b].mean():.3%}")
