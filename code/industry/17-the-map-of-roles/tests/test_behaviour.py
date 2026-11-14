"""What chapter 17's steps claim, as properties: every derived row cites a board of the ledger;
the families add up to every posting; a word match is never counted where the substring is not;
a part of a posting never names a keyword more often than the whole; the hand sample is the
pattern's own verdict beside the reader's. A mutant that matches substrings must count 'rl' in
'world'. The derived tables are rebuilt from the cache where it exists (reference: CI has none)."""
import contextlib
import csv
import importlib.util
import io
import re
import runpy
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["jobs_families.csv", "jobs_keywords.csv", "jobs_books.csv", "jobs_substring.csv",
          "jobs_token_words.csv", "jobs_audit.csv", "jobs_titles.csv", "jobs_rl_sample.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_openai_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name, base=DATA):
    return list(csv.DictReader((base / name).open(encoding="utf8")))


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_families_add_up():
    s = step("s01_postings.py")
    by_firm = {}
    for (f, x), v in s["n"].items():
        assert x in s["FAMILIES"]
        by_firm[f] = by_firm.get(f, 0) + v
    assert by_firm == {"Anthropic": 673, "OpenAI": 833, "xAI": 294, "Cohere": 121, "Scale AI": 170}
    for r in load("jobs_families.csv"):
        assert int(r["with_required"]) <= int(r["with_qualifications"]) <= int(r["postings"])


def test_words_within_substrings():
    rows = {(r["firm"], r["family"], r["token"], r["rule"]): int(r["postings"])
            for r in load("jobs_substring.csv")}
    for (f, x, t, rule), v in rows.items():
        if rule == "word":
            assert v <= rows[f, x, t, "substring"]


def test_parts_within_whole():
    kw = {(r["firm"], r["family"], r["keyword"], r["where"]): int(r["postings"])
          for r in load("jobs_keywords.csv")}
    for (f, x, k, w), v in kw.items():
        if w in ("required", "preferred", "unmarked"):
            assert v <= kw[f, x, k, "qualifications"] <= kw[f, x, k, "any"]
    books = {int(b) for r in load("keyword_books.csv") for b in r["books"].split(";") if b}
    assert books <= set(range(1, 23))


def test_substring_mutant():
    line = "join a world-class team early and share a url"
    assert "rl" in line                                    # the substring rule says yes
    assert not re.search(r"reinforcement learning|\brl\b|\brlhf\b", line)
    s = step("s02_substring.py")
    assert sum(int(r["postings"]) for r in s["sub"] if r["token"] == "rl") == 1355


def test_hand_sample():
    rows = load("jobs_rl_sample.csv")
    assert len(rows) == 20 and len({r["posting"] for r in rows}) == 20
    assert sum(r["pattern"] == r["hand"] for r in rows) == 17


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    spec = importlib.util.spec_from_file_location("derive_jobs", HERE / "derive" / "derive_jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shutil.copy(DATA / "keyword_books.csv", tmp_path / "keyword_books.csv")
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    for name in TABLES[:-1]:
        assert (tmp_path / name).read_text() == (DATA / name).read_text(), name
