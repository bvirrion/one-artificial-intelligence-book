"""A promotion no one randomised: 40 markets of the generated shop (chapter 23)."""
import numpy as np
from promo import ESTIMATORS, load, prepare

SEEDS = range(20)  # 20 worlds for each strength of selection
print("mean error of each estimator over 20 worlds, in log orders (truth +0.08)")
print("selection     growth  adjusted  weighted  own trends   opted in")
for selection in (0.0, 0.5, 1.0, 1.5, 2.0):  # 0: markets opt in by a coin flip
    errors, opted = {k: [] for k in ESTIMATORS}, []
    for seed in SEEDS:
        panel = load(seed=seed, selection=selection)
        m = prepare(panel)
        opted.append(m.treated.sum())
        for name, f in ESTIMATORS.items():
            errors[name].append(f(m) - panel.attrs["true_effect"])
    row = "".join(f"{np.mean(errors[k]):+10.4f}" for k in ESTIMATORS)
    print(f"  {selection:3.1f}     {row}  {np.mean(opted):9.1f}")
