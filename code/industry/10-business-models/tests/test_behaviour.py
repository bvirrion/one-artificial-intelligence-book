"""What chapter 10's steps claim, as properties: every table row cites a ledger row; the blended price
lies between the input and output prices; the fitted decline recovers an exact exponential; a cap never
lowers the margin and a lower cap never lowers it either; run-rate equals trailing revenue without
growth and exceeds it with growth. A mutant fit that reads the slope's sign the wrong way must fail."""
import contextlib
import csv
import io
import math
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("api_prices_history.csv", "price_fixed_capability.csv", "price_decline_rates.csv",
                 "consumer_plans.csv", "runrate_statements.csv", "filed_revenue.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_blended_between():
    s = step("s01_prices.py")
    for r in s["prices"]:
        assert min(r["input"], r["output"]) <= s["blended"](r) <= max(r["input"], r["output"])
    assert s["blended"]({"input": 1.0, "output": 5.0}) == 2.0


def fit_ok(fit):
    pts = [(t / 4, 50.0 * 10 ** (-t / 4)) for t in range(6)]       # exactly 10x a year
    return abs(fit(pts) - 10.0) < 1e-9


def test_decline_fit():
    s = step("s02_decline.py")
    assert fit_ok(s["factor_per_year"])
    assert abs(s["halving_months"](2.0) - 12.0) < 1e-12

    def mutant(points):
        return 1 / s["factor_per_year"](points)

    assert not fit_ok(mutant)


def test_caps_raise_margin():
    s = step("s06_caps.py")
    tokens = s["tokens"]
    margins = []
    for cap in (None, 100e6, 50e6, 25e6, 10e6, 5e6):
        served = tokens if cap is None else s["capped"](tokens, cap)
        _, rev, cost = s["band"](served, 0, 100)
        margins.append(s["gross_margin"](rev, cost))
    assert margins == sorted(margins)
    n, rev, cost = s["band"](tokens, 0, 100)
    parts = [s["band"](tokens, lo, hi) for lo, hi in ((0, 50), (50, 90), (90, 99), (99, 100))]
    assert sum(p[0] for p in parts) == n and math.isclose(sum(p[2] for p in parts), cost)


def test_run_rate():
    s = step("s07_runrate.py")
    flat = s["series"](0.0)
    assert math.isclose(s["run_rate"](flat, 23), s["trailing"](flat, 23))
    ratios = [s["run_rate"](m, 23) / s["trailing"](m, 23) for m in map(s["series"], (0.01, 0.05, 0.1))]
    assert 1 < ratios[0] < ratios[1] < ratios[2]
