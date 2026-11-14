"""Exercise 8: the lenient grader against the number of attempts, on the last step."""
import _path  # noqa: F401
from proxies import best_of, policy

model = policy(seed=1)
for k in (1, 2, 4, 16, 64):
    reported, right = best_of(model, "dbl", 80, k, seed=30 + k, grader="lenient")
    print(f"{k:2} attempts: reported {sum(reported) / 80:.3f}, right {sum(right) / 80:.3f}")
