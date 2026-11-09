"""Importance weights on a buffer of four, and what they do to the expected update."""
import numpy as np

priority = np.array([1.0, 1.0, 1.0, 5.0])
error = np.array([0.0, 0.0, 0.0, 4.0])
for alpha, beta in ((1.0, 0.0), (1.0, 1.0), (0.5, 1.0)):
    p = priority**alpha / (priority**alpha).sum()
    w = (len(p) * p) ** -beta
    w /= w.max()
    print(f"alpha {alpha}, beta {beta}: P {np.round(p, 4)}, weights {np.round(w, 4)},"
          f" expected update {float((p * w * error).sum()):.4f}, uniform {error.mean():.4f}")
