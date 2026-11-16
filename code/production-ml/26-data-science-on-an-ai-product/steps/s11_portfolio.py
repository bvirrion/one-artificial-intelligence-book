"""A portfolio of experiments shipped on a proxy metric (chapter 26)."""
import numpy as np

rng = np.random.default_rng(0)
N, NOISE = 20_000, 0.5  # experiments per row; the proxy's standard error
print("true effects on the proxy and on the goal: normal, sd 1, correlation rho")
print("share of shipped changes that lose on the goal")
print("   rho   ship if proxy > 0   ship if proxy significant   arccos(rho) / pi")
for rho in (1.0, 0.9, 0.7, 0.5, 0.3, 0.0, -0.3):
    proxy = rng.standard_normal(N)
    goal = rho * proxy + np.sqrt(1 - rho**2) * rng.standard_normal(N)
    seen = proxy + NOISE * rng.standard_normal(N)  # what the test measures
    any_win, significant = proxy > 0, seen > 1.96 * NOISE
    print(f"  {rho:+.1f}   {np.mean(goal[any_win] < 0):17.3f}   "
          f"{np.mean(goal[significant] < 0):25.3f}   {np.arccos(rho) / np.pi:16.3f}")
