"""Exercise 2: the half-life and weight of recency, saving everything and appending."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from year import replay, score  # noqa: E402

for half_life, weight in ((None, 0.0), (7, 1.0), (30, 1.0), (90, 1.0), (365, 1.0), (30, 0.3),
                          (90, 0.3)):
    fixed, moved, _, _ = score(replay(half_life=half_life, weight=weight)[1])
    print(f"half-life {str(half_life):4} weight {weight}: never changed {fixed:.3f},"
          f" changed {moved:.3f}")
