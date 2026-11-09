"""We want variance 4. Passing it to rng.normal runs without complaint."""
import numpy as np

rng = np.random.default_rng(1)
variance = 4.0
wrong = rng.normal(0.0, variance, size=1_000_000)
right = rng.normal(0.0, np.sqrt(variance), size=1_000_000)
print(f"passed the variance:  sample variance {wrong.var():.3f}  largest {np.abs(wrong).max():.1f}")
print(f"passed the root:      sample variance {right.var():.3f}  largest {np.abs(right).max():.1f}")
