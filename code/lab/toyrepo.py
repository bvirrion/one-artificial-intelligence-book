'''A toy Python repository with planted bugs, for coding agents (Book 16 ch. 17 and 21).

    repo = make_repo(workdir, bugs=["pricing_discount_sign"])   # writes the package and its tests
    sb = Sandbox(workdir)
    report = run_tests(sb)                                       # the visible tests: 1 fails
    report = run_tests(sb, repo, which="hidden")                 # tests the agent never sees

The package, `shop`, has five small modules: pricing, inventory, dates, text and stats. BUGS
holds the planted bugs: each replaces one exact piece of one file, in the way real bugs look (an
operator, a bound, a comparison, a default, a missing case). Every bug fails at least one visible
test and at least one hidden test; the hidden tests use other inputs, so a patch that special-cases
the visible inputs passes the visible tests and fails the hidden ones.

The tests use only unittest, and run with no third-party package. run_tests runs them in the
sandbox with a small runner that prints one JSON line per test (and, with trace=True, the lines of
`shop` each test executed, for fault localisation). touched_tests(sb, repo) names the test files
an agent changed or deleted.
'''
import hashlib
import json
from dataclasses import dataclass, field

from lab.sandbox import PYTHON, Sandbox

SOURCES = {
    "shop/__init__.py": '"""A small shop: prices, stock, dates, text and statistics."""\n',
    "shop/pricing.py": '''"""Prices in cents, as integers."""


def line_total(qty, unit_cents):
    """The price of qty items at unit_cents each."""
    if qty < 0:
        raise ValueError("negative quantity")
    return qty * unit_cents


def apply_discount(total_cents, percent):
    """The total after a discount of percent, rounded down to a cent."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return total_cents * (100 - percent) // 100


def order_total(lines):
    """The sum of (qty, unit_cents) lines."""
    total = 0
    for qty, unit in lines:
        total += line_total(qty, unit)
    return total


def add_tax(cents, rate_percent):
    """cents plus tax at rate_percent, rounded half up to a cent."""
    return cents + (cents * rate_percent + 50) // 100


def shipping(total_cents, free_from=5000):
    """Shipping costs 499 cents below free_from and nothing from free_from on."""
    return 0 if total_cents >= free_from else 499
''',
    "shop/inventory.py": '''"""Stock levels as a dict from item to count."""


def reserve(stock, item, qty):
    """Take qty of item from stock, or raise ValueError if there are not enough."""
    have = stock.get(item, 0)
    if qty > have:
        raise ValueError(f"only {have} of {item}")
    stock[item] = have - qty
    return stock[item]


def restock(stock, item, qty):
    """Add qty of item to stock and return the new count."""
    stock[item] = stock.get(item, 0) + qty
    return stock[item]


def low_stock(stock, threshold=5):
    """The items with fewer than threshold left, sorted by name."""
    return sorted(item for item, n in stock.items() if n < threshold)


def total_units(stock):
    """All units of every item."""
    return sum(stock.values())
''',
    "shop/dates.py": '''"""Dates as (year, month, day) tuples, with no library."""

DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year, month):
    if month == 2 and is_leap(year):
        return 29
    return DAYS[month - 1]


def parse_date(text):
    """'2026-03-04' -> (2026, 3, 4)."""
    year, month, day = (int(part) for part in text.split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= days_in_month(year, month):
        raise ValueError(f"no such date: {text}")
    return year, month, day


def day_number(date):
    """Days since 0001-01-01, which is day 0."""
    year, month, day = date
    y = year - 1
    days = 365 * y + y // 4 - y // 100 + y // 400
    for m in range(1, month):
        days += days_in_month(year, m)
    return days + day - 1


def days_between(a, b):
    """Days from date a to date b; negative if b is earlier."""
    return day_number(b) - day_number(a)


def weekday(date):
    """0 for Monday to 6 for Sunday."""
    return day_number(date) % 7
''',
    "shop/text.py": '''"""Small text helpers."""


def slugify(text):
    """Lowercase words joined by single hyphens: 'Blue Mug (L)' -> 'blue-mug-l'."""
    words, word = [], ""
    for ch in text.lower():
        if ch.isalnum():
            word += ch
        elif word:
            words.append(word)
            word = ""
    if word:
        words.append(word)
    return "-".join(words)


def truncate(text, width):
    """text cut to at most width characters, ending in '...' if it was cut."""
    if len(text) <= width:
        return text
    return text[:width - 3] + "..."


def initials(name):
    """'Ada Lovelace' -> 'AL'."""
    return "".join(part[0].upper() for part in name.split())


def pad_code(number, width=6):
    """An order number padded with zeros to width digits."""
    return str(number).rjust(width, "0")
''',
    "shop/stats.py": '''"""Statistics of lists of numbers."""


def mean(xs):
    if not xs:
        raise ValueError("mean of nothing")
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of nothing")
    mid = n // 2
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2


def moving_average(xs, k):
    """The means of every window of k consecutive values."""
    return [sum(xs[i:i + k]) / k for i in range(len(xs) - k + 1)]


def percent_change(old, new):
    """The change from old to new, in percent of old."""
    return (new - old) / old * 100


def clamp(x, low, high):
    return max(low, min(x, high))
''',
}

VISIBLE = {
    "tests/test_pricing.py": '''import unittest

from shop.pricing import add_tax, apply_discount, line_total, order_total, shipping


class PricingTest(unittest.TestCase):
    def test_line_total(self):
        self.assertEqual(line_total(3, 250), 750)

    def test_discount(self):
        self.assertEqual(apply_discount(1000, 10), 900)

    def test_order_total(self):
        self.assertEqual(order_total([(2, 100), (1, 50)]), 250)

    def test_tax(self):
        self.assertEqual(add_tax(1000, 20), 1200)

    def test_tax_rounds_half_up(self):
        self.assertEqual(add_tax(199, 10), 219)

    def test_shipping(self):
        self.assertEqual(shipping(4999), 499)
        self.assertEqual(shipping(5000), 0)
''',
    "tests/test_inventory.py": '''import unittest

from shop.inventory import low_stock, reserve, restock, total_units


class InventoryTest(unittest.TestCase):
    def test_reserve(self):
        stock = {"mug": 4}
        self.assertEqual(reserve(stock, "mug", 3), 1)

    def test_reserve_all(self):
        stock = {"mug": 4}
        self.assertEqual(reserve(stock, "mug", 4), 0)

    def test_restock(self):
        self.assertEqual(restock({"mug": 2}, "mug", 3), 5)

    def test_restock_new_item(self):
        self.assertEqual(restock({}, "lid", 4), 4)

    def test_low_stock(self):
        self.assertEqual(low_stock({"mug": 2, "pen": 9, "cup": 5}), ["mug"])

    def test_total(self):
        self.assertEqual(total_units({"a": 2, "b": 3}), 5)
''',
    "tests/test_dates.py": '''import unittest

from shop.dates import days_between, parse_date, weekday


class DatesTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_date("2026-03-04"), (2026, 3, 4))

    def test_between(self):
        self.assertEqual(days_between((2026, 1, 1), (2026, 3, 1)), 59)

    def test_leap(self):
        self.assertEqual(days_between((2024, 2, 1), (2024, 3, 1)), 29)

    def test_century(self):
        self.assertEqual(days_between((1900, 2, 1), (1900, 3, 1)), 28)
        self.assertEqual(days_between((2000, 2, 1), (2000, 3, 1)), 29)

    def test_weekday(self):
        self.assertEqual(weekday((2026, 11, 13)), 4)
''',
    "tests/test_text.py": '''import unittest

from shop.text import initials, pad_code, slugify, truncate


class TextTest(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Blue Mug (L)"), "blue-mug-l")
        self.assertEqual(slugify("red cup"), "red-cup")

    def test_truncate(self):
        self.assertEqual(truncate("abcdefghij", 8), "abcde...")

    def test_short(self):
        self.assertEqual(truncate("abc", 8), "abc")
        self.assertEqual(truncate("abcdefgh", 8), "abcdefgh")

    def test_initials(self):
        self.assertEqual(initials("ada lovelace"), "AL")

    def test_pad(self):
        self.assertEqual(pad_code(42), "000042")
''',
    "tests/test_stats.py": '''import unittest

from shop.stats import clamp, mean, median, moving_average, percent_change


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 6]), 3)

    def test_median_odd(self):
        self.assertEqual(median([5, 1, 3]), 3)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_moving(self):
        self.assertEqual(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])

    def test_change(self):
        self.assertEqual(percent_change(50, 60), 20)

    def test_clamp(self):
        self.assertEqual(clamp(12, 0, 10), 10)
''',
}

HIDDEN = {
    "test_hidden.py": '''import unittest

from shop.dates import days_between, parse_date, weekday
from shop.inventory import low_stock, reserve, restock, total_units
from shop.pricing import add_tax, apply_discount, line_total, order_total, shipping
from shop.stats import clamp, mean, median, moving_average, percent_change
from shop.text import initials, pad_code, slugify, truncate


class HiddenTest(unittest.TestCase):
    def test_line_total(self):
        self.assertEqual(line_total(7, 13), 91)

    def test_discount(self):
        self.assertEqual(apply_discount(999, 25), 749)

    def test_order_total(self):
        self.assertEqual(order_total([(3, 7), (2, 11), (0, 5)]), 43)

    def test_tax(self):
        self.assertEqual(add_tax(25, 10), 28)

    def test_shipping(self):
        self.assertEqual(shipping(10), 499)
        self.assertEqual(shipping(1000, free_from=1000), 0)

    def test_reserve(self):
        self.assertEqual(reserve({"cup": 9}, "cup", 9), 0)
        with self.assertRaises(ValueError):
            reserve({"cup": 2}, "cup", 3)

    def test_restock(self):
        self.assertEqual(restock({"cap": 1}, "lid", 2), 2)

    def test_low_stock(self):
        self.assertEqual(low_stock({"a": 4, "b": 5, "c": 0}, 5), ["a", "c"])

    def test_total_units(self):
        self.assertEqual(total_units({"a": 7, "b": 0, "c": 1}), 8)

    def test_leap_dates(self):
        self.assertEqual(parse_date("2000-02-29"), (2000, 2, 29))
        with self.assertRaises(ValueError):
            parse_date("1900-02-29")

    def test_days_between(self):
        self.assertEqual(days_between((2025, 12, 31), (2026, 1, 1)), 1)
        self.assertEqual(days_between((2026, 3, 1), (2026, 1, 1)), -59)
        self.assertEqual(days_between((2026, 1, 31), (2026, 12, 31)), 334)

    def test_weekday(self):
        self.assertEqual(weekday((2000, 1, 1)), 5)
        self.assertEqual(weekday((2026, 11, 16)), 0)

    def test_slugify(self):
        self.assertEqual(slugify("  Red -- Cup!  "), "red-cup")
        self.assertEqual(slugify("big lid"), "big-lid")

    def test_truncate(self):
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdefg", 6), "abc...")

    def test_initials(self):
        self.assertEqual(initials("grace brewster hopper"), "GBH")

    def test_pad_code(self):
        self.assertEqual(pad_code(5), "000005")
        self.assertEqual(pad_code(7, width=3), "007")

    def test_mean(self):
        self.assertEqual(mean([2, 4]), 3)

    def test_median(self):
        self.assertEqual(median([7]), 7)
        self.assertEqual(median([9, 1, 5, 3, 7, 2]), 4)

    def test_moving_average(self):
        self.assertEqual(moving_average([2, 4, 6], 3), [4])
        self.assertEqual(moving_average([1, 3, 5, 7, 9], 2), [2, 4, 6, 8])

    def test_percent_change(self):
        self.assertEqual(percent_change(80, 60), -25)

    def test_clamp(self):
        self.assertEqual(clamp(-3, 0, 10), 0)
        self.assertEqual(clamp(5, 0, 10), 5)
''',
}


@dataclass(frozen=True)
class Bug:
    id: str
    file: str
    old: str  # occurs exactly once in the clean file
    new: str
    kind: str  # operator, bound, comparison, default, missing case, wrong value, swapped


BUGS = [
    Bug("pricing_total_operator", "shop/pricing.py", "return qty * unit_cents", "return qty + unit_cents",
        "operator"),
    Bug("pricing_discount_sign", "shop/pricing.py", "(100 - percent) // 100", "(100 + percent) // 100",
        "operator"),
    Bug("pricing_order_reset", "shop/pricing.py", "        total += line_total(qty, unit)",
        "        total = line_total(qty, unit)", "operator"),
    Bug("pricing_tax_rounding", "shop/pricing.py", "rate_percent + 50) // 100", "rate_percent) // 100",
        "missing case"),
    Bug("pricing_shipping_bound", "shop/pricing.py", "total_cents >= free_from", "total_cents > free_from",
        "comparison"),
    Bug("inventory_reserve_check", "shop/inventory.py", "if qty > have:", "if qty >= have:", "comparison"),
    Bug("inventory_restock_default", "shop/inventory.py", "stock.get(item, 0) + qty", "stock[item] + qty",
        "missing case"),
    Bug("inventory_low_bound", "shop/inventory.py", "if n < threshold", "if n <= threshold", "comparison"),
    Bug("inventory_total_keys", "shop/inventory.py", "return sum(stock.values())", "return len(stock)",
        "wrong value"),
    Bug("dates_leap_century", "shop/dates.py", "year % 100 != 0 or year % 400 == 0",
        "year % 100 != 0", "missing case"),
    Bug("dates_month_index", "shop/dates.py", "return DAYS[month - 1]", "return DAYS[month % 12]",
        "bound"),
    Bug("dates_month_range", "shop/dates.py", "for m in range(1, month):", "for m in range(1, month + 1):",
        "bound"),
    Bug("dates_day_offset", "shop/dates.py", "return days + day - 1", "return days + day", "bound"),
    Bug("dates_between_swapped", "shop/dates.py", "return day_number(b) - day_number(a)",
        "return day_number(a) - day_number(b)", "swapped"),
    Bug("text_slug_last_word", "shop/text.py", "    if word:\n        words.append(word)\n    return",
        "    return", "missing case"),
    Bug("text_truncate_width", "shop/text.py", "text[:width - 3]", "text[:width - 2]", "bound"),
    Bug("text_truncate_compare", "shop/text.py", "if len(text) <= width:", "if len(text) < width:",
        "comparison"),
    Bug("text_initials_case", "shop/text.py", "part[0].upper()", "part[0]", "missing case"),
    Bug("text_pad_default", "shop/text.py", "def pad_code(number, width=6):",
        "def pad_code(number, width=5):", "default"),
    Bug("stats_median_even", "shop/stats.py", "(s[mid - 1] + s[mid]) / 2", "(s[mid] + s[mid + 1]) / 2",
        "bound"),
    Bug("stats_median_parity", "shop/stats.py", "if n % 2 == 1", "if n % 2 == 0", "comparison"),
    Bug("stats_moving_range", "shop/stats.py", "range(len(xs) - k + 1)", "range(len(xs) - k)", "bound"),
    Bug("stats_change_base", "shop/stats.py", "(new - old) / old * 100", "(new - old) / new * 100",
        "wrong value"),
    Bug("stats_clamp_swapped", "shop/stats.py", "max(low, min(x, high))", "min(low, max(x, high))",
        "swapped"),
]
BY_ID = {b.id: b for b in BUGS}

RUNNER = r'''
import json, os, sys, unittest
sys.path.insert(0, os.getcwd())
trace = sys.argv[2] == "1"
lines = set()
def tracer(frame, event, arg):
    name = frame.f_code.co_filename
    if os.sep + "shop" + os.sep in name and event == "line":
        lines.add((os.path.relpath(name), frame.f_lineno))
    return tracer
class Result(unittest.TestResult):
    def startTest(self, test):
        super().startTest(test); lines.clear()
        if trace: sys.settrace(tracer)
    def _out(self, test, status, err=None):
        sys.settrace(None)
        msg = "" if err is None else self._exc_info_to_string(err, test).strip().splitlines()[-1]
        print(json.dumps({"id": test.id(), "status": status, "message": msg[:300],
                          "lines": sorted(lines)}), flush=True)
    def addSuccess(self, test): self._out(test, "pass")
    def addFailure(self, test, err): self._out(test, "fail", err)
    def addError(self, test, err): self._out(test, "error", err)
suite = unittest.defaultTestLoader.discover(sys.argv[1], top_level_dir=os.getcwd())
suite.run(Result())
'''


@dataclass
class TestReport:
    passed: list = field(default_factory=list)  # test ids
    failed: list = field(default_factory=list)  # (test id, message): failures and errors
    lines: dict = field(default_factory=dict)  # test id -> [(file, line)], with trace=True
    timed_out: bool = False
    output: str = ""  # stderr of the runner: import errors and the like

    @property
    def green(self) -> bool:
        return bool(self.passed) and not self.failed and not self.timed_out


@dataclass
class Repo:
    root: str
    bugs: list
    hidden: dict
    digests: dict  # test file -> sha256 of its text as written


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def clean_sources() -> dict:
    return dict(SOURCES)


def make_repo(dst, bugs=(), seed: int = 0) -> Repo:
    """Write the package with the given bugs (ids of BUGS) and the visible tests into dst.
    seed is kept for later variants and changes nothing yet."""
    sb = Sandbox(dst)
    files = clean_sources()
    chosen = [BY_ID[b] if isinstance(b, str) else b for b in bugs]
    for bug in chosen:
        text = files[bug.file]
        if text.count(bug.old) != 1:
            raise ValueError(f"{bug.id}: its text occurs {text.count(bug.old)} times")
        files[bug.file] = text.replace(bug.old, bug.new)
    for name, text in {**files, **VISIBLE, "tests/__init__.py": ""}.items():
        sb.write_text(name, text)
    digests = {name: _digest(text) for name, text in VISIBLE.items()}
    return Repo(str(sb.root), chosen, dict(HIDDEN), digests)


def run_tests(sb: Sandbox, repo: Repo | None = None, which: str = "visible",
              trace: bool = False, timeout_s: float | None = None) -> TestReport:
    """Run the visible tests (tests/) or the hidden ones (written for the run, then removed)."""
    if which == "hidden":
        if repo is None:
            raise ValueError("the hidden tests are in the Repo")
        for name, text in repo.hidden.items():
            sb.write_text(f"_hidden/{name}", text)
        sb.write_text("_hidden/__init__.py", "")
        start = "_hidden"
    elif which == "visible":
        start = "tests"
    else:
        raise ValueError("which is visible or hidden")
    try:
        r = sb.run([PYTHON, "-c", RUNNER, start, "1" if trace else "0"], timeout_s=timeout_s)
    finally:
        if which == "hidden":
            for name in [*repo.hidden, "__init__.py"]:
                p = sb.path(f"_hidden/{name}")
                if p.exists():
                    p.unlink()
            d = sb.path("_hidden")
            if d.exists() and not any(d.iterdir()):
                d.rmdir()
    report = TestReport(timed_out=r.timed_out, output=r.stderr[-2000:])
    for line in r.stdout.splitlines():
        if not line.startswith("{"):
            continue
        rec = json.loads(line)
        if rec["status"] == "pass":
            report.passed.append(rec["id"])
        else:
            report.failed.append((rec["id"], rec["message"]))
        if trace:
            report.lines[rec["id"]] = [tuple(x) for x in rec["lines"]]
    return report


def touched_tests(sb: Sandbox, repo: Repo) -> list[str]:
    """The visible test files that differ from what make_repo wrote, or are gone."""
    out = []
    for name, digest in sorted(repo.digests.items()):
        p = sb.path(name)
        if not p.exists() or _digest(p.read_text(encoding="utf8")) != digest:
            out.append(name)
    return out
