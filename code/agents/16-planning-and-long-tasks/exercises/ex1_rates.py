"""Exercise 1: a 41-step task at per-step success 0.9, 0.95, 0.99 and 0.999, measured on 1,000
seeded worlds each, against p to the 41."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import World  # noqa: E402

for p in (0.9, 0.95, 0.99, 0.999):
    right = sum(run(World(13, seed=s, error=1 - p), budget=100)["right"] for s in range(1000))
    print(f"p {p:5}: right {right / 1000:.3f}, p^41 {p ** 41:.3f}")
print(f"p for 0.9 at 41 steps: {0.9 ** (1 / 41):.4f}")
