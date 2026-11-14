"""Exercise 3: with no wrong answer at all, how many messages does it take for the Wilson
interval's upper end to fall to 0.01, and what can each rollout stage show?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402

n = next(n for n in range(1, 2000) if mean_ci([0] * n, method="wilson").high <= 0.01)
print(f"0 wrong of n: the upper end reaches 0.01 at n = {n}")
for stage, size in (("5 %", 70), ("25 %", 459), ("100 %", 1843)):
    print(f"{stage:5} stage, {size:4} messages, none wrong: upper end "
          f"{mean_ci([0] * size, method='wilson').high:.4f}")
k = next(k for k in range(100)
         if mean_ci([1] * k + [0] * (1843 - k), method="wilson").low > 0.01)
print(f"wrong answers in 1843 messages for the lower end to pass 0.01: {k}")
