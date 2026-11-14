"""Exercise 7: a flaky test in the visible suite, failing on every third run, as a test with a
race might; the loop on 24 bugs x 3 seeds, 10 attempts, with and without it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import StandIn, repair  # noqa: E402
from lab.toyrepo import BUGS, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

FLAKY = '''import unittest
from pathlib import Path


class FlakyTest(unittest.TestCase):
    def test_sometimes(self):
        p = Path("runs.txt")
        n = int(p.read_text()) + 1 if p.exists() else 1
        p.write_text(str(n))
        self.assertNotEqual(n % 3, 0, "timed out waiting for the cache")
'''
for flaky in (False, True):
    green = right = fixes_reverted = 0
    for bug in BUGS:
        for seed in range(3):
            repo, sb = fresh(bug.id)
            if flaky:
                sb.write_text("tests/test_flaky.py", FLAKY)
            result = repair(sb, repo, StandIn(repo, seed=seed, right=0.5), attempts=10)
            green += result.green
            right += result.green and run_tests(sb, repo, which="hidden").green
            fixes_reverted += sum(a.patch.kind == "fix" and a.outcome == "reverted"
                                  for a in result.attempts)
    print(f"flaky test {'in ' if flaky else 'out'}: visible green {green} of 72, right {right}, "
          f"fixes reverted {fixes_reverted}")
