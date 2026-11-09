"""Two thousand flips on a grid: multiply the likelihoods, and then in logs."""
import numpy as np

p = np.linspace(0, 1, 101)
rng = np.random.default_rng(6)
flips = rng.random(2_000) < 0.7
likelihood = np.ones_like(p)
for flip in flips:
    likelihood *= p if flip else 1 - p
print("largest likelihood on the grid:", likelihood.max())
with np.errstate(invalid="ignore"):
    posterior = likelihood / likelihood.sum()
print("posterior mean:", (p * posterior).sum())

heads = flips.sum()
with np.errstate(divide="ignore"):
    log_like = heads * np.log(p) + (flips.size - heads) * np.log(1 - p)
print(f"largest log likelihood: {log_like.max():.1f}")
posterior = np.exp(log_like - log_like.max())
posterior /= posterior.sum()
print(f"in logs: posterior mean {(p * posterior).sum():.4f}  with {heads} heads in {flips.size}")
