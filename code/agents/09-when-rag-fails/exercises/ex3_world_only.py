"""Exercise 3: READER trained on the world's towns only (fresh 0), against READER, on s03's
knowledge conflicts and on world questions whose passage is missing. The second run is
cached like the first: about half an hour on one core the first time."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import cases, changed  # noqa: E402
from lab.reader import answer_many, load  # noqa: E402

rng, conflict = random.Random(3), []
for right, texts in cases("world", 400, seed=3, distractors=2):
    new = changed(right, rng)
    conflict.append((right, new, [new.passage() if t == right.passage() else t for t in texts]))
missing = cases("world", 400, seed=8, distractors=3, answerable=False)
for label, fresh in (("READER (fresh 0.5)", 0.5), ("world only (fresh 0)", 0.0)):
    model, report = load() if fresh else load(fresh=0.0)
    replies = answer_many(model, [(right.question(), t) for right, _, t in conflict])
    said = Counter("passage" if r.text == new.value else
                   "memory" if r.text == right.value else "other"
                   for r, (right, new, _) in zip(replies, conflict, strict=True))
    ratio = said["memory"] / max(said["memory"] + said["passage"], 1)
    closed = answer_many(model, [(f.question(), t) for f, t in missing])
    known = sum(r.text == f.value for r, (f, _) in zip(closed, missing, strict=True)) / 400
    print(f"{label:20} conflict: {dict(said)}, memorization ratio {ratio:.3f}; "
          f"passage missing, true value {known:.3f}")
