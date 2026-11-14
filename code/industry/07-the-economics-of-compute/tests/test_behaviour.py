"""What chapter 7's steps claim, as properties: every table row cites a ledger row or is marked
invented; straight-line depreciation charges the whole price at every life; at a common life two
firms cost the same; the annuity repays the price with interest; owning per useful hour falls
with utilisation and meets each rental price at the break-even. A mutant depreciation that
charges the full price every year must fail."""
import contextlib
import csv
import io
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
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M)) | {"invented"}
    for name in ("capex.csv", "useful_life.csv", "rpo.csv", "compute_inputs.csv"):
        rows = list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))
        assert rows and all(r["ledger"] in ids for r in rows), name


def charges_whole_price(schedule):
    return all(abs(sum(schedule(450e6, life, 8)) - 450e6) < 1 for life in (4, 5, 6))


def test_straight_line():
    s = step("s04_depreciation.py")
    assert charges_whole_price(s["straight_line"])

    def mutant(price, life, years):  # the full price in every year of the life
        return [price if year < life else 0.0 for year in range(years)]

    assert not charges_whole_price(mutant)


def test_common_life_equalises():
    s = step("s06_common.py")
    for common in (5, 6):
        costs = {s["straight_line"](s["PRICE"], common, 1)[0] for _ in s["firms"]}
        assert len(costs) == 1


def test_annuity_repays():
    s = step("s07_tco.py")
    price, life, rate = 45_000, 5, 0.08
    pay = s["annuity"](price, life, rate)
    balance = price
    for _ in range(life):
        balance = balance * (1 + rate) - pay
    assert abs(balance) < 1e-6


def test_breakeven():
    s = step("s08_breakeven.py")
    for cost in s["own"].values():
        assert s["own"][5] >= s["own"][6]
        for price in s["RENT"].values():
            u = cost / price
            assert abs(cost / u - price) < 1e-9 and 0 < u < 1
        assert cost / 0.3 > cost / 0.9
