"""Exercise 3: the posterior variance over beta_k, r_k, and the variance term of the bound,
at steps 1, 2, 10, 100 and 1000."""
import _path  # noqa: F401
from s02_closed_form import ALPHA_BAR

for k in (1, 2, 10, 100, 1000):
    r = (1 - ALPHA_BAR[k - 1]) / (1 - ALPHA_BAR[k])
    term = r - 1 - r.log() if r > 0 else float("inf")
    print(f"step {k:4d}: r_k {r:.4f}, variance term (r - 1 - ln r) {term:.4f}")
