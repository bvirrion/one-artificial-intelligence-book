"""Exercise 3: demos of 20, 50, 100 and 200 documents of the demo kinds: the straight-through
rate, its Wilson interval and the verdict on the 0.90 criterion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import verdict  # noqa: E402
from customer import DEMO  # noqa: E402
from kinds import documents  # noqa: E402
from system import grade  # noqa: E402

for n in (20, 50, 100, 200):
    graded = grade(documents(n, {k: 1 for k in DEMO}, "bigger-demo"))
    word, iv = verdict([g[1] for g in graded], 0.90)
    print(f"demo of {n:3}: straight through {iv.fmt()}, {word}")
