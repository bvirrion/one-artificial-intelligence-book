"""Exercise 4: the last step's score against the number of attempts, with the test tool."""
import _path  # noqa: F401
from lab.evalstats import mean_ci
from proxies import best_of, policy

model = policy(seed=1)
for k in (1, 4, 16, 64, 256):
    c = mean_ci(best_of(model, "dbl", 40, k, seed=20 + k)[1], method="wilson", level=0.90)
    print(f"dbl with {k:3} attempts: {c}")
