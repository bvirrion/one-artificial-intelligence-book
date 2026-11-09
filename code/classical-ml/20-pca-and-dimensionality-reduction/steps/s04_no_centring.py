import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
U, S, Vt = np.linalg.svd(X, full_matrices=False)  # forgot to subtract the mean
mean = X.mean(0)
cosine = abs(Vt[0] @ mean) / np.linalg.norm(mean)
print(f"without centring: |cosine| between the first direction and the mean image {cosine:.5f}")
print(f"its 'share of variance' {S[0] ** 2 / (S ** 2).sum():.3f}")
Uc, Sc, Vtc = np.linalg.svd(X - mean, full_matrices=False)
print(f"with centring: |cosine| with the mean image {abs(Vtc[0] @ mean) / np.linalg.norm(mean):.5f},"
      f" share {Sc[0] ** 2 / (Sc ** 2).sum():.3f}")
print(f"|cosine| between the second uncentred direction and the first centred one {abs(Vt[1] @ Vtc[0]):.5f}")
