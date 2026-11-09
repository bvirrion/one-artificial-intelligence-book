import numpy as np
from s01_knn import knn_predict, moons
from s05_smo_core import smo
from s10_rings import decision, rbf

X, y, Xt, yt = moons()
signed, signed_t = 2.0 * y - 1, 2.0 * yt - 1
gamma = 5.0
vote = rbf(Xt, X, gamma) @ signed
alpha, b, _ = smo(rbf(X, X, gamma), signed, C=1.0)
machine = decision(alpha, b, signed, rbf(Xt, X, gamma))
print(f"k-NN, k = 15           test {np.mean(knn_predict(X, y, Xt, 15) == yt):.3f}  rows it keeps {len(y)}")
print(f"kernel-weighted vote   test {np.mean(np.sign(vote) == signed_t):.3f}  rows it keeps {len(y)}")
kept = int((alpha > 1e-6).sum())
print(f"support vector machine test {np.mean(np.sign(machine) == signed_t):.3f}  rows it keeps {kept}")
