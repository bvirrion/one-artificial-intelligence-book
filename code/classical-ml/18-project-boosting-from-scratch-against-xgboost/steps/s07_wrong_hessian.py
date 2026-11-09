import numpy as np
from s02_binner_fixed import Binner, table
from s05_booster import boost, predict_margin
from s06_acceptance import SETTINGS, acceptance, library

X, y = table()
Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
binner = Binner().fit(Xa)
m_lib, _ = library(Xa, ya, Xb, **SETTINGS)
for name, hessian in (("p(1 - p)", lambda p: p * (1 - p)), ("1, a first draft", np.ones_like)):
    trees, losses = boost(binner.transform(Xa), ya, hessian=hessian, **SETTINGS)
    gap, corr, passed = acceptance(yb, predict_margin(trees, binner.transform(Xb)), m_lib)
    print(f"h = {name}: training log-loss after 10 and 100 rounds {losses[9]:.4f}, {losses[99]:.4f}")
    print(f"    against XGBoost: AUC gap {gap:+.4f}, correlation {corr:.3f}, {'passed' if passed else 'FAILED'}")
