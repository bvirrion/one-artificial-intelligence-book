"""Exercise 3: estimate how often a link stalls from step times alone. Simulated step times: 9 ms with a little noise,
plus 200 ms with probability p. A step over 100 ms counts as a stall."""
import numpy as np

rng = np.random.default_rng(3)
for p, n in ((0.01, 400), (0.05, 400), (0.01, 40000)):
    steps = 9 + rng.normal(0, 1, n) + 200 * (rng.random(n) < p)
    est = np.mean(steps > 100)
    print(f"true p {p:.2f}  steps {n:5d}  estimate {est:.4f}  standard error {np.sqrt(est * (1 - est) / n):.4f}")
