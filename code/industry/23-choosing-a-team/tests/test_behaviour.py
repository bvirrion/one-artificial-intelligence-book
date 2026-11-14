"""What chapter 23's steps claim, as properties: every typed or derived row cites the ledger or
says it is invented; vesting never exceeds the grant and never falls; the cliff is a step; the
two offers' headlines are equal while their cash by month is not (the failure, reproduced by a
mutant that spreads the grant evenly); the price model keeps its mean; the seven-year limit
forfeits about (1 - h)^7 of the paths; the equity counts cover every posting of chapter 21's
count. The equity table is rebuilt from the cache where it exists (reference: CI has none)."""
import contextlib
import csv
import importlib.util
import io
import re
import runpy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["vesting_terms.csv", "tender_offers.csv", "jobs_equity.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_cohere_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name):
    return list(csv.DictReader((DATA / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(r["ledger"] in ids for r in rows), name
    assert {r["ledger"] for r in load("offers.csv")} == {"invented"}


def test_vesting_shape():
    s = step("s03_by_month.py")
    for o in s["offers"].values():
        v = [s["vested"](o, m) for m in range(0, 61)]
        assert all(b >= a for a, b in zip(v, v[1:], strict=False)) and max(v) == 1.0
        assert v[11] == 0 and v[12] == 0.25                     # the cliff is a step
    a, b = s["offers"].values()
    assert s["received"](a, 48) == s["received"](b, 48) == 1_600_000


def test_headline_mutant():
    s2, s3 = step("s02_headline.py"), step("s03_by_month.py")
    a, b = s3["offers"].values()
    assert s2["headline"](a) == s2["headline"](b) == 400_000
    even = {name: [int(o["salary"]) * m / 12 + int(o["grant"]) * m / 48 for m in range(1, 49)]
            for name, o in s3["offers"].items()}
    assert even["A public"] == even["B private"]          # the mutant sees one offer
    assert s3["received"](a, 11, True) > s3["received"](b, 11, True)    # the months do not


def test_price_model():
    s = step("s04_price_paths.py")
    p = s["price_paths"](0.6, np.random.default_rng(1))
    assert abs(p[:, -1].mean() - 1) < 0.05 and np.median(p[:, -1]) < 0.8
    s5 = step("s05_liquidity.py")
    assert abs((s5["equity"] == 0).mean() - 0.85 ** 7) < 0.02


def test_equity_counts():
    total = Counter()
    for r in load("jobs_pay_structure.csv"):
        total[r["firm"]] += int(r["postings"])
    eq = Counter()
    for r in load("jobs_equity.csv"):
        eq[r["firm"]] += int(r["postings"])
        assert int(r["amount_stated"]) <= int(r["postings"])
    assert eq == total and sum(eq.values()) == 2091


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    spec = importlib.util.spec_from_file_location("derive_equity", HERE / "derive" / "derive_equity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    assert (tmp_path / "jobs_equity.csv").read_text() == (DATA / "jobs_equity.csv").read_text()
    assert not mod.SENTENCE.search("optional equity donation matching")
