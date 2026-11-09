import numpy as np
from s01_pca import pca
from sklearn.datasets import load_wine

data = load_wine()  # bundled with scikit-learn: 178 wines, 13 chemical measurements, 3 cultivars
X, names = data.data, data.feature_names
for label, table in (("raw", X), ("standardised", (X - X.mean(0)) / X.std(0))):
    mean, S, Vt = pca(table)
    top = np.argsort(-np.abs(Vt[0]))[:2]
    print(f"{label:12s} first component: {S[0] ** 2 / (S ** 2).sum():.3f} of the variance;"
          f" largest weights {names[top[0]]} {Vt[0, top[0]]:+.3f}, {names[top[1]]} {Vt[0, top[1]]:+.3f}")
print(f"standard deviation of proline {X[:, 12].std():.1f}; of hue {X[:, 10].std():.3f}")
