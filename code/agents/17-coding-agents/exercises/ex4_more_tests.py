"""Exercise 4: localisation from the visible tests, and from the visible and hidden tests
together: where the bug's line ranks."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import suspicion  # noqa: E402
from lab.toyrepo import BUGS, TestReport, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s03_localise import rank  # noqa: E402

rows = []
for bug in BUGS:
    repo, sb = fresh(bug.id)
    v = run_tests(sb, trace=True)
    h = run_tests(sb, repo, which="hidden", trace=True)
    both = TestReport(v.passed + h.passed, v.failed + h.failed, {**v.lines, **h.lines})
    rows.append((bug.id, len(v.failed), len(both.failed), rank(bug, suspicion(v)),
                 rank(bug, suspicion(both))))
for label, i in (("visible", 3), ("visible and hidden", 4)):
    found = [r[i] for r in rows if r[i] is not None]
    print(f"{label:18}: first {sum(r == 1 for r in found):2}, first five "
          f"{sum(r <= 5 for r in found):2}, mean rank {sum(found) / len(found):.2f}")
print(f"failing tests a bug: visible {sum(r[1] for r in rows) / 24:.2f}, "
      f"visible and hidden {sum(r[2] for r in rows) / 24:.2f}")
for bug, _, _, before, after in rows:
    if before != after:
        print(f"  {bug}: rank {before} -> {after}")
