"""Exercise 7: TUNED trained 500, 1000 and 2000 steps: right with no passage, and the tokens
trained, a token trained counting three."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE  # noqa: E402
from lab.reader import answer_many  # noqa: E402
from tune import load  # noqa: E402

for steps in (500, 1000, 2000):
    model, report = load(steps=steps)
    replies = answer_many(model, [(f.question(), []) for f in CATALOGUE])
    right = sum(r.text == f.value for r, f in zip(replies, CATALOGUE, strict=True)) / 400
    print(f"{steps:4} steps: right {right:.3f}, {3 * report['tokens']:,} token passes,"
          f" {report['seconds']} s")
