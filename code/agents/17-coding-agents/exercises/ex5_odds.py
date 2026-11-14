"""Exercise 5: the stand-in's chance of writing the fix when it looks at the bug's line, against
what the loop achieves; 24 bugs x 3 seeds, 10 attempts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import StandIn, repair  # noqa: E402
from lab.toyrepo import BUGS, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

for right in (0.2, 0.5, 0.9):
    green = hidden = attempts = 0
    for bug in BUGS:
        for seed in range(3):
            repo, sb = fresh(bug.id)
            result = repair(sb, repo, StandIn(repo, seed=seed, right=right), attempts=10)
            green += result.green
            hidden += result.green and run_tests(sb, repo, which="hidden").green
            attempts += len(result.attempts) if result.green else 0
    print(f"right={right}: visible green {green} of 72, hidden green too {hidden}, "
          f"{attempts / green:.1f} attempts a green run")
