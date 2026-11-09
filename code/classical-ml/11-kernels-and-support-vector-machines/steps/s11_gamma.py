import numpy as np
from s05_smo_core import smo
from s10_rings import decision, rbf, rings

X, y, Xt, yt = rings(noise=0.15)
print("gamma     support  train   test")
for gamma in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
    alpha, b, _ = smo(rbf(X, X, gamma), y, C=1.0)
    train = np.mean(np.sign(decision(alpha, b, y, rbf(X, X, gamma))) == y)
    test = np.mean(np.sign(decision(alpha, b, y, rbf(Xt, X, gamma))) == yt)
    print(f"{gamma:<9} {int((alpha > 1e-6).sum()):7d} {train:6.3f} {test:6.3f}")
