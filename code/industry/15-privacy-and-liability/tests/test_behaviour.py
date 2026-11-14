"""What chapter 15's steps claim, as properties: every table row cites a ledger row; every later
decision changes an earlier action of the table, on or after its date, and carries no questions
of its own; a status on a day never comes from a decision taken after it; every outcome has a
class. A mutant that reads the outcome column as a status must disagree with the record today."""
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


def rows():
    return list(csv.DictReader((ROOT / "data/industry/enforcement.csv").open(encoding="utf8")))


def test_table_cites_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    table = rows()
    assert len(table) == 16 and all(set(r["ledger"].split(";")) <= ids for r in table)


def test_changes_point_back():
    by_id = {r["id"]: r for r in rows()}
    questions = set(step("s02_by_question.py")["QUESTIONS"])
    for r in by_id.values():
        date.fromisoformat(r["date"])
        if r["changes"]:
            first = by_id[r["changes"]]
            assert not first["changes"] and first["date"] <= r["date"] and not r["questions"]
        else:
            assert set(r["questions"].split(";")) <= questions


def test_status_respects_dates():
    s = step("s04_status.py")
    assert set(s["CLASS"]) >= {r["outcome"] for r in rows()}
    for day in (date(2023, 4, 27), date(2023, 4, 28), date(2026, 3, 17), date(2026, 3, 18)):
        for held in s["table"](day).values():
            assert date.fromisoformat(held["date"]) <= day
    g1 = next(r for r in s["actions"] if r["id"] == "G1")
    assert s["status"](g1, date(2023, 4, 27))["outcome"] == "limitation"
    assert s["status"](g1, date(2023, 4, 28))["outcome"] == "lifted"
    assert len(s["table"](date(2023, 1, 1))) == 0 and len(s["table"]()) == 12


def test_outcome_column_is_stale():
    s = step("s04_status.py")

    def mutant(r, when=s["TODAY"]):   # reads the outcome column as the status, as s03 does
        return r

    today = {r["id"]: s["status"](r)["outcome"] for r in s["actions"]}
    stale = {r["id"]: mutant(r)["outcome"] for r in s["actions"]}
    assert sorted(k for k in today if today[k] != stale[k]) == ["C4", "D1", "G1", "G3"]
