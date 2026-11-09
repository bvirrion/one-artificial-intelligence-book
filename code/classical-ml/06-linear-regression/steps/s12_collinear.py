import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, scores, split
from s06_more import NAMES, design

table = make_rentals()
X, count = design(table), table["count"]
wide = np.column_stack([X, table["feel"]])
train, test = split(len(count))
narrow_w, wide_w = fit(X[train], count[train]), fit(wide[train], count[train])
print(f"correlation of temp and feel {np.corrcoef(table['temp'], table['feel'])[0, 1]:.4f}")
print(f"condition number {np.linalg.cond(X):.0f} without feel, {np.linalg.cond(wide):.0f} with")
print(f"coefficient of temp {narrow_w[NAMES.index('temp')]:.0f} without feel, {wide_w[NAMES.index('temp')]:.0f} with")
print(f"coefficient of feel {wide_w[-1]:.0f}")
r2_narrow, r2_wide = scores(X[test], count[test], narrow_w)[1], scores(wide[test], count[test], wide_w)[1]
print(f"test R2 {r2_narrow:.4f} without, {r2_wide:.4f} with")
moved = np.abs(X[test] @ narrow_w - wide[test] @ wide_w)
print(f"largest change in a test prediction {moved.max():.0f}, median {np.median(moved):.0f}")
