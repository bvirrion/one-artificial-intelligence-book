"""What chapter 14's steps claim, as properties: every table row cites a ledger row; every joining
points to a row of the table with a date; following joinings never adds a proceeding and is
idempotent; every ruling names a case of the table and a known question and side. A mutant that
counts complaints as proceedings must break the count on the day of reading."""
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
    for name in ("cases.csv", "rulings.csv"):
        table = rows(name)
        assert table and all(set(r["ledger"].split(";")) <= ids for r in table), name


def test_joinings_point_to_rows():
    cases = {r["id"]: r for r in rows("cases.csv")}
    for r in cases.values():
        if r["into"]:
            assert r["into"] in cases and date.fromisoformat(r["joined"]).year >= int(r["filed"])
        if r["related"]:
            assert r["related"] in cases and not r["into"]


def test_proceedings_only_shrink():
    s = step("s03_proceedings.py")
    for year in range(2020, 2027):
        when = date(year, 12, 31)
        p = s["proceedings"](when)
        assert len(p) <= sum(map(len, p.values()))
        for pid, held in p.items():
            assert all(s["root"](r, when)["id"] == pid for r in held)
            assert s["root"](s["ids"][pid], when)["id"] == pid
    assert len(s["proceedings"]()) == 14 and sum(map(len, s["proceedings"]().values())) == 28


def test_rulings_named():
    s = step("s04_rulings.py")
    cases = {r["id"] for r in rows("cases.csv")}
    for r in s["rulings"]:
        assert r["case"] in cases and r["question"] in s["QUESTIONS"] and r["for"] in s["SIDES"]
    assert sum(s["matrix"](s["rulings"]).values()) == len(s["rulings"])
    assert sum(s["matrix"](s["rulings"], date(2024, 12, 31)).values()) == 5


def test_counting_rows_overcounts():
    s = step("s03_proceedings.py")

    def mutant(when):            # counts every complaint as its own proceeding: the failure of s02
        return {r["id"]: [r] for r in s["complaints"] if int(r["filed"]) <= when.year}

    today = date(2026, 11, 13)
    assert len(mutant(today)) == 28 and len(s["proceedings"](today)) == 14
    openai = [pid for pid in s["proceedings"](today) if "OpenAI" in s["ids"][pid]["developers"]]
    assert len(openai) == 3
