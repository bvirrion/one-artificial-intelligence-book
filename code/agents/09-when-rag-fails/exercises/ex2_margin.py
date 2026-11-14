"""Exercise 2: READER's margin on right and on wrong answers, with the right passage among
three (s02's fresh cases)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import cases  # noqa: E402
from lab.reader import answer_many, load  # noqa: E402

model, _ = load()
batch = cases("fresh", 400, seed=2, distractors=2)
replies = answer_many(model, [(f.question(), t) for f, t in batch])
right = np.array([r.text == f.value for r, (f, _) in zip(replies, batch, strict=True)])
margin = np.array([r.margin for r in replies])
for name, m in (("right", margin[right]), ("wrong", margin[~right])):
    q = np.quantile(m, [0.25, 0.5, 0.75])
    print(f"{name}: {len(m)} answers, margin quartiles {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}")
order = np.argsort(margin)
print(f"of the 40 lowest margins, {int((~right[order[:40]]).sum())} are wrong answers; "
      f"of the 40 highest, {int((~right[order[-40:]]).sum())}")
