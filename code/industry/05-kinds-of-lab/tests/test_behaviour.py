"""What chapter 5's steps claim, as properties: every table row cites a ledger row; the alias table maps
names to labs without cycles; splitting rows never loses a row; the lab count never ranks a merged lab
below any of its own names; the kinds partition each year; the access classes cover every label. A mutant
alias lookup that ignores multi-organisation rows must fail. The check of the derived table against the raw
download is reference: CI has no download cache."""
import contextlib
import csv
import io
import re
import runpy
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
RAW = ROOT / ".data-cache/industry/epoch_notable_ai_models_2026-11-13.csv"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in ("orgs.csv", "aliases.csv", "ai_index.csv", "epoch_orgs.csv"):
        rows = load(name)
        assert rows and all(r["ledger"] in ids for r in rows), name


def test_aliases_point_to_labs():
    aliases = {a["name"]: a for a in load("aliases.csv")}
    for a in aliases.values():
        assert aliases.get(a["lab"], a)["lab"] == a["lab"]  # one step reaches a lab that maps to itself


def lab_counts(labs, rows):
    return Counter(lab for m in rows for lab in labs(m))


def test_merged_lab_not_below_its_names():
    s = step("s03_aliases.py")
    plain = Counter(m["organization"] for m in s["year"])
    merged = lab_counts(s["labs"], s["year"])
    for name, a in s["ALIAS"].items():
        assert merged[a["lab"]] >= plain[name]
    assert all(s["labs"](m) for m in s["year"] if m["organization"])


def test_mutant_ignoring_joint_rows_fails():
    s = step("s03_aliases.py")

    def mutant(row):  # the mutant: a row with several organisations credits nobody
        names = row["organization"].split(";")
        return s["labs"](row) if len(names) == 1 else set()

    def property_holds(labs):  # every organisation of a joint row gets credit for it
        counts = lab_counts(labs, s["year"])
        return all(counts[lab] >= sum(lab in s["labs"](m) for m in s["year"] if ";" in m["organization"])
                   for lab in ("Stanford University", "Google DeepMind"))

    assert property_holds(s["labs"]) and not property_holds(mutant)


def test_kinds_partition_years():
    s = step("s04_kinds.py")
    for y, c in s["by_year"].items():
        assert sum(c.values()) == sum(m["date"].startswith(y) for m in s["models"])
        assert set(c) <= set(s["KINDS"])


def test_access_classes():
    s = step("s06_publish.py")
    labels = {m["accessibility"] for m in s["models"]}
    assert {s["access"](x) for x in labels} <= {"weights", "API or hosted", "none or unknown"}
    assert s["access"]("Open weights (non-commercial)") == "weights"


@pytest.mark.reference
def test_derived_matches_download():
    if not RAW.exists():
        pytest.skip("no download cache")
    raw = list(csv.DictReader(RAW.open(encoding="utf8")))
    assert len(raw) == 1092 and sum(r["Publication date"] >= "2015-01-01" for r in raw) == len(load("epoch_orgs.csv"))
