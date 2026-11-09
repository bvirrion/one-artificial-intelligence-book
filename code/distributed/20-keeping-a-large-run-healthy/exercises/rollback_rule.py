"""Exercise 5: the rollback rule's threshold against the detection delay, and what an hour of delay is worth."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s10_decide import LOOK, R, T, costs  # noqa: E402

for delay in (0.5, 1, 3, 6, 12, 24):
    c = {p: min(costs(p, delay=delay, look=1e9).values()) for p in (0.2, 0.5)}  # no stopping to look
    print(f"delay {delay:4} h: roll back if p > {(T + R) / (T + R + delay):.3f};",
          f"expected loss at p = 0.2: {c[0.2]:.2f} h, at p = 0.5: {c[0.5]:.2f} h")
print(f"with stopping to look ({LOOK} h): it beats continuing when p > {LOOK / 6:.3f} and rolling back when p <",
      f"{1 - LOOK / (T + R):.3f}, at a delay of 6 h")
