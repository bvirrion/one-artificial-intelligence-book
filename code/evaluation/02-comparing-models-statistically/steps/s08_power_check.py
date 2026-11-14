import numpy as np
from lab.evalstats import paired_diff, power_paired

# Tasks whose B - A is +1, -1 or 0, with mean 0.03 and sd 0.38: is the formula's power right?
rng = np.random.default_rng(2)
mu, sd, n = 0.03, 0.38, 1200
q = sd ** 2 + mu ** 2  # share of tasks where the versions differ (chapter 1, problem)
probs = [(q + mu) / 2, (q - mu) / 2, 1 - q]
rejects = [paired_diff(rng.choice([1.0, -1.0, 0.0], size=n, p=probs), np.zeros(n)).p < 0.05
           for _ in range(2000)]
print(f"simulated power {np.mean(rejects):.3f}  formula {power_paired(sd, mu, n):.3f}")
rejects = [paired_diff(rng.choice([1.0, -1.0, 0.0], size=n, p=[q / 2, q / 2, 1 - q]),
                       np.zeros(n)).p < 0.05 for _ in range(2000)]
print(f"no difference at all: rejects {np.mean(rejects):.3f} of 2000 evals at 0.05")
