"""Exercise 3: Ochiai against Tarantula on the 24 bugs: where the bug's line ranks."""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import suspicion  # noqa: E402
from lab.toyrepo import BUGS, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # s03 prints its own run on import
    from s03_localise import rank  # noqa: E402

reports = {}
for bug in BUGS:
    repo, sb = fresh(bug.id)
    reports[bug.id] = run_tests(sb, trace=True)
for formula in ("ochiai", "tarantula"):
    ranks = [rank(b, suspicion(reports[b.id], formula)) for b in BUGS]
    found = [r for r in ranks if r is not None]
    print(f"{formula:9}: first {sum(r == 1 for r in found):2}, first five {sum(r <= 5 for r in found):2},"
          f" mean rank {sum(found) / len(found):.2f} over {len(found)} bugs")
