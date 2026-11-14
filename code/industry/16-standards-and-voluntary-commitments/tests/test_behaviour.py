"""What chapter 16's steps claim, as properties: every table row cites a ledger row; the coverage
table has one cell per card and item, each in one of four states; the heading check and the
content agree exactly where the step says; every commitment's items are items of the table. A
mutant that trusts the headings must disagree with the content in the 14 cells the step lists."""
import contextlib
import csv
import io
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["cards.csv", "card_coverage.csv", "commitments.csv", "third_party.csv", "standards.csv"]


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_coverage_is_complete():
    s = step("s03_content.py")
    assert len(s["cards"]) == 6 and len(s["ITEMS"]) == 10
    assert set(s["cell"]) == {(c, i) for c in s["cards"] for i in s["ITEMS"]}
    assert {x["state"] for x in s["cell"].values()} <= {"R", "D", "N", "A"}
    assert all(x["heading"] in "01" and x["evidence"] for x in s["cell"].values())


def test_commitment_items_exist():
    items = set(step("s03_content.py")["ITEMS"])
    for m in load("commitments.csv"):
        assert set(m["items"].split(";")) <= items


def test_heading_mutant():
    s = step("s03_content.py")

    def mutant(x):   # trusts the heading, as s02 does
        return x["heading"] == "1"

    wrong = sorted(k for k, x in s["cell"].items() if mutant(x) != (x["state"] in s["DONE"]))
    assert len(wrong) == 14
    assert sorted(s["false_yes"]) == [("claude4", "chem"), ("claude4", "radnuc"),
                                      ("gemini25pro", "deception"), ("llama4", "radnuc"),
                                      ("o3", "chem")]


def test_third_party_counts():
    rows = load("third_party.csv")
    assert len(rows) == 21 and {r["with_developer"] for r in rows} <= {"yes", "no", "not stated"}
