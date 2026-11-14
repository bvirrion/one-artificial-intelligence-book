"""Exercise 6: the point judge on replies about the 300 held-out words of lab.tasks, which
neither its training replies nor s01's replies use."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import describe, rubric  # noqa: E402
from judges import judge  # noqa: E402
from lab.tasks import word_lists  # noqa: E402

rng, new = random.Random(5), word_lists()[1]
for name, words in (("seen words", word_lists()[0]), ("held-out words", new)):
    test = []
    for _ in range(1000):
        w = rng.choice(words)
        test.append((w, *describe(rng, w, rng.choices("xyz", (0.45, 0.45, 0.10))[0])))
    p = judge("point")([w for w, *_ in test], [r for _, r, _ in test])
    j = [x > 0.5 for x in p]
    agree = sum(a == (rubric(w, r) == 3) for a, (w, r, _) in zip(j, test, strict=True))
    print(f"{name:<15} judge vs program {agree / 1000:.3f}  judge score {sum(j) / 1000:.3f}"
          f"  truth {sum(g == 3 for *_, g in test) / 1000:.3f}")
