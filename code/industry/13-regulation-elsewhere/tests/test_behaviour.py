"""What chapter 13's steps claim, as properties: every table row cites a ledger row; every threshold names a
text of the instruments table; the comparison by number alone counts more than the comparison with conditions
on every date; a text counts no model while it does not apply. A mutant that drops the date checks must break
the last property."""
import contextlib
import csv
import io
import re
import runpy
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def rows(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("instruments.csv", "thresholds.csv", "cac_filings.csv"):
        table = rows(name)
        assert table and all(set(r["ledger"].split(";")) <= ids for r in table), name


def test_thresholds_name_texts():
    texts = {r["instrument"] for r in rows("instruments.csv")}
    assert {t["instrument"] for t in rows("thresholds.csv")} <= texts
    for r in rows("instruments.csv"):
        if r["effective"]:
            assert r["adopted"] <= r["effective"]
        if r["ended"]:
            assert r["adopted"] <= r["ended"]


def test_conditions_only_remove():
    s = step("s04_conditions.py")
    for t in s["load"]("thresholds.csv"):
        for d in s["DATES"]:
            before, after = (int(x) for x in s["cell"](t, d).split("->"))
            assert after <= before
            if not s["in_effect"](t, d):
                assert after == 0
    eo = next(t for t in s["load"]("thresholds.csv") if t["provision"] == "s. 4.2(b)(i)")
    assert not s["in_effect"](eo, date(2026, 11, 13)) and s["in_effect"](eo, date(2024, 12, 31))


def test_number_alone_overcounts():
    s3 = step("s03_compare.py")
    bio = next(t for t in s3["thresholds"] if "biological" in t["other"])
    assert len(s3["above"](bio, s3["models"])) == 157

    def mutant(t, when):        # forgets dates and conditions: the failure of s03
        return s3["above"](t, s3["models"])

    s4 = step("s04_conditions.py")
    eo = next(t for t in s4["load"]("thresholds.csv") if t["provision"] == "s. 4.2(b)(i)")
    assert len(mutant(eo, date(2026, 11, 13))) > 0
    assert s4["cell"](eo, date(2026, 11, 13)).split("->")[1].strip() == "0"
