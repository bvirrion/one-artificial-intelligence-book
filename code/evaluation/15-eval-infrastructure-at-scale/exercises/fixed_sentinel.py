"""Exercise 4: the four-checks grader with sum() restored, under the two sentinels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from graders import checks_suite, fixed_checks, four_checks, sentinels  # noqa: E402

for grader in (four_checks, fixed_checks):
    low, high = sentinels(checks_suite(grader))
    print(f"{grader.__name__:12}  null {low:.2f}  oracle {high:.2f}")
