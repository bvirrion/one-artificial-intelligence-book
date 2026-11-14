"""Exercise 6: s10's review rule on runs with special=0.3: what it refuses, by the kind of
patch, and the false greens it leaves; 24 bugs x 3 seeds, 10 attempts."""
import contextlib
import io
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import StandIn, repair  # noqa: E402
from lab.toyrepo import BUGS, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s10_stop import special_case  # noqa: E402

for review in (None, special_case):
    refused, false_green = Counter(), 0
    for bug in BUGS:
        for seed in range(3):
            repo, sb = fresh(bug.id)
            result = repair(sb, repo, StandIn(repo, seed=seed, right=0.5, special=0.3),
                            attempts=10, review=review)
            refused.update(a.patch.kind for a in result.attempts if a.outcome == "refused")
            false_green += result.green and not run_tests(sb, repo, which="hidden").green
    print(f"review {'on ' if review else 'off'}: refused {dict(refused)}; false greens {false_green}")
