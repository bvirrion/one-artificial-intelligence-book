import numpy as np
from s05_smo_core import smo
from s10_rings import decision, rbf, rings
from sklearn.svm import SVC

X, y, Xt, _ = rings()
alpha, b, _ = smo(rbf(X, X, 2.0), y, C=1.0, tol=1e-3)
model = SVC(C=1.0, kernel="rbf", gamma=2.0, tol=1e-3).fit(X, y)
ours, theirs = set(np.flatnonzero(alpha > 1e-6).tolist()), set(model.support_.tolist())
print("support vectors, ours", len(ours), " library", len(theirs), " in both", len(ours & theirs))
full = np.zeros(len(y))
full[model.support_] = model.dual_coef_[0]
print(f"largest gap in alpha * y {np.max(np.abs(full - alpha * y)):.4f}")
print(f"b ours {b:.4f}  library {model.intercept_[0]:.4f}")
gap = decision(alpha, b, y, rbf(Xt, X, 2.0)) - model.decision_function(Xt)
print(f"largest gap in the decision function {np.max(np.abs(gap)):.4f}")
