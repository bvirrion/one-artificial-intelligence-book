"""Exercise 5: the share of accepted papers a second committee rejects, at the subjective
share the published experiments fit (0.71), with more reviewers per paper."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from review import two_committees  # noqa: E402

for k in (1, 2, 3, 4, 5, 7, 10, 20):
    sim = two_committees(0.71, reviewers=k)
    print(f"{k:3} reviewers: rejected by the other {sim['rejected by the other']:.3f}, "
          f"accepted in the true top {sim['accepted in the true top']:.3f}")
