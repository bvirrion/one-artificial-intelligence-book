"""Exercise 6: one slice of echo items per word length, 3 to 8 letters, B against the candidate,
Holm across the six slices."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import _items, model  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.evalstats import holm  # noqa: E402
from lab.tasks import word_lists  # noqa: E402

seen = word_lists()[0]
rows = []
for n in range(3, 9):
    suite = h.Suite.from_tasks(f"echo {n}", _items("echo", [w for w in seen if len(w) == n],
                                                   "Repeat: {}", str))
    old, new = h.run(suite, model("B")), h.run(suite, model("candidate"))
    rows.append((n, len(suite.items), old.score()["all"].estimate, old.compare(new)))
flags = holm([d.test.p for *_, d in rows])
for (n, size, b, d), flag in zip(rows, flags, strict=True):
    print(f"echo, {n} letters  n {size:>3}  B {b:.3f}  candidate - B {d.interval.estimate:+.3f}  "
          f"p {d.test.p:.2g}  {'REGRESSION' * flag}".rstrip())
