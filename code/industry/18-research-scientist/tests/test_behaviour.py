"""What chapter 18's steps claim, as properties: every derived or typed row cites the ledger; each
family's doctorate categories add up to its postings; the naive count is never below the typed
one; a typed venue rate agrees with the rate the venue stated; the consistency tables add up;
the noise model fits what it was fitted to. A mutant that calls every doctorate line required
must reproduce the failure's count. The derived tables are rebuilt from the cache where it
exists (reference: CI has none)."""
import contextlib
import csv
import importlib.util
import io
import re
import runpy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["jobs_phd.csv", "jobs_evidence.csv", "venues.csv", "consistency.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_anthropic_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name, base=DATA):
    return list(csv.DictReader((base / name).open(encoding="utf8")))


def derive_module():
    spec = importlib.util.spec_from_file_location("derive_phd", HERE / "derive" / "derive_phd.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_categories_add_up():
    fam = {(r["firm"], r["family"]): int(r["postings"]) for r in load("jobs_families.csv")
           if r["family"] in ("research scientist", "research engineer")}
    typed, naive = {}, {}
    for r in load("jobs_phd.csv"):
        key = (r["firm"], r["family"])
        if r["category"] == "names a doctorate":
            naive[key] = int(r["postings"])
        else:
            typed[key] = typed.get(key, 0) + int(r["postings"])
            if r["category"] != "none":
                naive.setdefault(key, 0)
    assert typed == fam
    asked = {}
    for r in load("jobs_phd.csv"):
        if r["category"] not in ("none", "names a doctorate"):
            key = (r["firm"], r["family"])
            asked[key] = asked.get(key, 0) + int(r["postings"])
    for key, v in asked.items():
        assert v <= naive[key]
    for r in load("jobs_evidence.csv"):
        assert int(r["postings"]) <= fam.get((r["firm"], r["family"]), 0)


def test_failure_mutant():
    mod = derive_module()
    lines = [("Ideally you'd have", "PhD or equivalent preferred"),
             ("You might thrive in this role if you", "Hold a Ph.D. or other degree"),
             ("Minimum qualifications", "PhD in chemistry")]
    assert all(mod.PHD.search(line) for _, line in lines)            # the failure: all three
    assert [mod.line_kind(h, line) for h, line in lines] == ["preferred", "or equivalent", "required"]
    assert mod.line_kind("About the role", "for someone considering a PhD later") is None
    s = step("s02_phd.py")
    assert sum(int(r["postings"]) for r in s["phd"]) == 16


def test_venue_rates():
    for r in load("venues.csv"):
        if r["submissions"] and r["accepted"] and r["stated_rate"]:
            rate = 100 * int(r["accepted"]) / int(r["submissions"])
            assert abs(rate - float(r["stated_rate"])) < 1.0, (r["venue"], r["year"])
    s = step("s04_venues.py")
    assert all(0.20 < s["rate"](r) < 0.35 for r in s["rows"] if s["rate"](r) is not None)


def test_consistency():
    for r in load("consistency.csv"):
        parts = [int(r[k]) for k in ("both_accept", "first_only", "second_only", "both_reject")]
        assert sum(parts) == int(r["papers"])


def test_noise_model():
    sys.path.insert(0, str(HERE / "exercises"))
    from noise import agree, fit
    rho = fit(0.227, 0.494)
    assert abs(agree(0.227, rho) - 0.494) < 1e-6 and 0.5 < rho < 0.6
    assert agree(0.10, rho) < agree(0.25, rho) < agree(0.50, rho)     # more selective, less overlap
    assert abs(agree(0.25, 0.0) - 0.25) < 1e-3                         # no signal: chance


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    mod = derive_module()
    (tmp_path / "data/industry").mkdir(parents=True)
    mod.ROOT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    for name in TABLES[:2]:
        assert (tmp_path / "data/industry" / name).read_text() == (DATA / name).read_text(), name
