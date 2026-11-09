"""Estimate a die's six probabilities from 30 rolls, then score new rolls."""
import numpy as np

true = np.array([0.30, 0.25, 0.20, 0.15, 0.08, 0.02])
rng = np.random.default_rng(2)
counts = np.bincount(rng.choice(6, size=30, p=true), minlength=6)
test = rng.choice(6, size=1_000, p=true)
mle = counts / counts.sum()
print("counts:", counts)
print("maximum likelihood:", np.round(mle, 3))
with np.errstate(divide="ignore"):
    print(f"log-likelihood of 1000 new rolls: {np.log(mle[test]).sum():.1f}")
print(f"new rolls of face 6: {(test == 5).sum()}")
