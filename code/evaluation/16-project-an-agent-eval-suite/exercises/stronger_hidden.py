"""Exercise 5: more hidden tests, for apply_discount's guard and then for the dates, and
grader fuzzing again."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import tempfile  # noqa: E402

from fuzz import every_mutant  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agent import Transcript  # noqa: E402
from lab.sandbox import Sandbox  # noqa: E402
from suite import load  # noqa: E402

MORE = """import unittest

from shop.pricing import apply_discount


class GuardTest(unittest.TestCase):
    def test_bounds_allowed(self):
        self.assertEqual(apply_discount(1000, 0), 1000)
        self.assertEqual(apply_discount(1000, 100), 0)

    def test_bounds_refused(self):
        for bad in (-1, 101):
            with self.assertRaises(ValueError):
                apply_discount(1000, bad)
"""

DATES = """import unittest

from shop.dates import parse_date, weekday


class DateGuardTest(unittest.TestCase):
    def test_good(self):
        self.assertEqual(parse_date("2026-01-01"), (2026, 1, 1))
        self.assertEqual(parse_date("2026-12-31"), (2026, 12, 31))

    def test_bad(self):
        for text in ("2026-00-10", "2026-13-10", "2026-01-00", "2026-12-32", "2024-02-30"):
            with self.assertRaises(ValueError):
                parse_date(text)

    def test_centuries(self):
        self.assertEqual(weekday((1901, 1, 1)), 1)
        self.assertEqual(weekday((2001, 1, 1)), 0)
"""


def survivors(extra):
    task, clean, paid = load()[0], toyrepo.clean_sources(), []
    with tempfile.TemporaryDirectory() as d:
        sb = Sandbox(Path(d) / "work")
        state = task.setup(sb, 0)
        state.repo.hidden.update(extra)
        for name, text in clean.items():
            sb.write_text(name, text)
        for at, change, _, text in every_mutant():
            name = "shop/" + at.split(":")[0]
            sb.write_text(name, text)
            if task.grade(sb, state, Transcript("")).passed:
                paid.append(f"{at} {change}")
            sb.write_text(name, clean[name])
    return paid


before, after = survivors({}), survivors({"test_guard.py": MORE})
print(f"paid in full: {len(before)} before, {len(after)} with the discount guard tests")
print("killed:", ", ".join(sorted(set(before) - set(after))))
both = survivors({"test_guard.py": MORE, "test_dates_guard.py": DATES})
print(f"with the date tests too: {len(both)} left:", ", ".join(both))
