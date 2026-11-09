import numpy as np
from s01_knn import knn_predict, moons

X, y, Xt, yt = moons()
print(f"both columns as they are     test {np.mean(knn_predict(X, y, Xt, 15) == yt):.3f}")
stretch = np.array([1000.0, 1.0])  # the first column now counts millimetres, not metres
print(f"first column in other units  test {np.mean(knn_predict(X * stretch, y, Xt * stretch, 15) == yt):.3f}")
mean, spread = X.mean(axis=0), X.std(axis=0)
same = np.mean(knn_predict((X - mean) / spread, y, (Xt - mean) / spread, 15) == yt)
print(f"both columns standardised    test {same:.3f}")
