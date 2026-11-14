"""What chapter 9's steps claim, as properties: every table row cites a ledger row; a value a year
over a range of terms brackets the value divided by any term in the range; the labelling cost is
proportional to items, raters and minutes; a majority of more raters is right more often when each
rater is better than chance, and never with one rater beyond the rater's own accuracy. A mutant
majority that counts ties as right must fail."""
import contextlib
import csv
import io
import re
import runpy
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("deals.csv", "data_revenue.csv", "vendors.csv", "vendor_figures.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_per_year_brackets():
    s = step("s03_annual.py")
    d = {"value": 120.0, "term": (2, 4)}
    low, high = s["per_year"](d)
    assert low <= 120 / 3 <= high and (low, high) == (30.0, 60.0)


def test_cost_proportional():
    s = step("s04_labels.py")
    base = s["cost"](1000, 3, 40.0)[1]
    assert abs(s["cost"](2000, 3, 40.0)[1] - 2 * base) < 1e-6
    assert abs(s["cost"](1000, 6, 40.0)[1] - 2 * base) < 1e-6
    assert abs(s["cost"](1000, 3, 40.0, minutes=4.0)[1] - 2 * base) < 1e-6


def majority_ok(majority):
    better = all(majority(k + 2, 0.7) > majority(k, 0.7) for k in (1, 3, 5, 7))
    worse = all(majority(k + 2, 0.4) < majority(k, 0.4) for k in (1, 3, 5))
    single = abs(majority(1, 0.75) - 0.75) < 1e-12
    return better and worse and single


def test_majority():
    s = step("s05_quality.py")
    assert majority_ok(s["majority_right"])

    def mutant(k, p):  # counts a tie (impossible for odd k) and the half below as right
        return sum(comb(k, j) * p**j * (1 - p) ** (k - j) for j in range(k // 2, k + 1))

    assert not majority_ok(mutant)
