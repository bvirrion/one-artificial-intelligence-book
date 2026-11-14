"""What chapter 21's steps claim, as properties: every derived row cites the ledger; the applied
sub-families add up to chapter 17's 245 applied postings; profile counts never exceed their
group; every posting falls in one place, with or without a range; the range for the three
states is counted at most once a posting. A mutant that pools first stated ranges reproduces
the failure. The derived tables are rebuilt from the cache where it exists (reference: CI has
none)."""
import contextlib
import csv
import importlib.util
import io
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["jobs_applied.csv", "jobs_applied_profiles.csv", "jobs_fde_duties.csv", "jobs_applied_lines.csv",
          "jobs_applied_books.csv", "jobs_applied_rescue.csv", "jobs_pay_bands.csv", "jobs_pay_tiers.csv",
          "jobs_pay_structure.csv", "jobs_pay_places.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_cohere_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name, base=DATA):
    return list(csv.DictReader((base / name).open(encoding="utf8")))


def derive_module():
    sys.path.insert(0, str(HERE / "derive"))
    spec = importlib.util.spec_from_file_location("derive_applied", HERE / "derive" / "derive_applied.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_tables_add_up():
    fam = Counter()
    for r in load("jobs_families.csv"):
        fam[r["family"]] += int(r["postings"])
    applied = sum(int(r["postings"]) for r in load("jobs_applied.csv") if not r["subfamily"].startswith("product"))
    assert applied == fam["applied AI and data science"] == 245
    size = {r["group"]: int(r["group_postings"]) for r in load("jobs_applied_profiles.csv")}
    assert size["research"] == fam["research scientist"] + fam["research engineer"] == 133
    assert size["software engineering"] == fam["software engineering"]
    assert sum(v for k, v in size.items() if k not in ("research", "software engineering")) == 245
    for r in load("jobs_applied_profiles.csv"):
        assert 0 <= int(r["postings"]) <= int(r["group_postings"])
    places = sum(int(r["postings"]) for r in load("jobs_pay_places.csv"))
    structure = sum(int(r["postings"]) for r in load("jobs_pay_structure.csv"))
    assert places == structure == sum(fam.values())
    stated = sum(int(r["postings"]) for r in load("jobs_pay_structure.csv") if r["ranges_stated"] != "0")
    first = sum(int(r["postings"]) for r in load("jobs_pay_bands.csv") if r["rule"] == "first stated")
    top = sum(int(r["postings"]) for r in load("jobs_pay_bands.csv") if r["rule"] == "SF, NY, Seattle")
    assert first == stated and top <= first
    lines = {(r["subfamily"], r["measure"]): int(r["sentences"]) for r in load("jobs_applied_lines.csv")}
    for s in {s for s, _ in lines}:
        assert lines[s, "keyword table"] <= lines[s, "with synonyms"] <= lines[s, "sentences"]


def test_pooled_mutant():
    s3, s4 = step("s03_ranges.py"), step("s04_by_location.py")
    pooled = s3["quantile"](s3["bands_of"]("first stated", "research engineer"), .5)
    fixed = s4["med"]["research engineer"]
    assert pooled == 410 and fixed == 340 and s4["med"]["software engineering"] == 350
    assert pooled > s4["med"]["software engineering"] > fixed     # the failure flips the order


def test_rules():
    mod = derive_module()
    assert mod.sub_family("Forward Deployed Engineer (FDE), Gov") == "forward deployed"
    assert mod.sub_family("Data Scientist, Forward Deployed") == "data science"       # first match
    assert re.search(mod.ACTIVITIES["building"], "build the agent")
    assert not re.search(mod.ACTIVITIES["building"], "own the relationship")
    import pay
    assert pay.tier("San Francisco, CA | Seattle, WA", "USD") == "SF, NY, Seattle"
    assert pay.tier("Washington, DC", "USD") == "other US"
    assert pay.tier("Washington DC/Hawaii", "USD") == "other US"
    assert pay.tier("Toronto", "CAD") == "outside US"
    assert pay.place("Memphis, TN") == "elsewhere in the US"
    assert pay.place("London, UK; San Francisco, CA") == "California, New York or Washington"


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    mod = derive_module()
    for name in ("keyword_books.csv", "applied_synonyms.csv"):
        (tmp_path / name).write_text((DATA / name).read_text())
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    for name in TABLES:
        assert (tmp_path / name).read_text() == (DATA / name).read_text(), name
