"""Exercise 8: is READER less sure when its memory and the passage disagree? Its margin on
400 world facts with the true passage and with a changed one (s03's cases), by what it said."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import cases, changed  # noqa: E402
from lab.reader import answer_many, load  # noqa: E402

model, _ = load()
rng, plain, swapped = random.Random(3), [], []
for right, texts in cases("world", 400, seed=3, distractors=2):
    new = changed(right, rng)
    plain.append((right, texts))
    swapped.append((right, new, [new.passage() if t == right.passage() else t for t in texts]))
same = answer_many(model, [(f.question(), t) for f, t in plain])
conflict = answer_many(model, [(f.question(), t) for f, _, t in swapped])
print(f"true passage: right {np.mean([r.text == f.value for r, (f, _) in zip(same, plain, strict=True)]):.3f}, "
      f"median margin {np.median([r.margin for r in same]):.2f}")
for kind in ("passage", "memory", "other"):
    m = [r.margin for r, (right, new, _) in zip(conflict, swapped, strict=True)
         if (r.text == new.value, r.text == right.value) == (kind == "passage", kind == "memory")]
    print(f"changed passage, said the {kind:7}: {len(m):3} answers, median margin "
          f"{np.median(m):.2f}")
