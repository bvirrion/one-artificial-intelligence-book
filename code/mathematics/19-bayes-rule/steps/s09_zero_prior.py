"""A prior that rules out a bias above one half. The coin's bias is 0.7."""
import numpy as np

p = np.linspace(0, 1, 101)
prior = np.where(p <= 0.5, 1.0, 0.0)
prior /= prior.sum()
rng = np.random.default_rng(3)
flips = rng.random(10_000) < 0.7
log_prior = np.log(prior, out=np.full_like(p, -np.inf), where=prior > 0)
for n in (10, 100, 1_000, 10_000):
    heads = flips[:n].sum()
    with np.errstate(divide="ignore"):
        log_post = log_prior + heads * np.log(p) + (n - heads) * np.log(1 - p)
    post = np.exp(log_post - log_post.max())
    post /= post.sum()
    print(f"{n:>6} flips, {heads:>5} heads: mode {p[post.argmax()]:.2f}  P(bias > 0.5) {post[p > 0.5].sum():.4f}")
