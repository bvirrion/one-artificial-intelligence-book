"""What chapter 20's steps claim, as properties: every derived row cites the ledger; the systems
sub-families add up to the 192 postings of chapter 17's family; synonyms only add coverage, and
dropping one only removes it; no tool count exceeds its sub-family. A mutant without the synonym
table reproduces the failure's coverage. The derived tables are rebuilt from the cache where it
exists (reference: CI has none), and so is the mutant."""
import contextlib
import csv
import importlib.util
import io
import re
import runpy
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"
LEDGER = ROOT / "sources/industry" / f"{HERE.name}.md"
TABLES = ["jobs_systems.csv", "jobs_systems_lines.csv", "jobs_systems_books.csv", "jobs_systems_rescue.csv",
          "jobs_systems_tools.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_cohere_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name, base=DATA):
    return list(csv.DictReader((base / name).open(encoding="utf8")))


def derive_module():
    spec = importlib.util.spec_from_file_location("derive_systems", HERE / "derive" / "derive_systems.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES + ["occupations.csv"]:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_tables_add_up():
    fam = sum(int(r["postings"]) for r in load("jobs_families.csv") if r["family"] == "infrastructure and systems")
    assert sum(int(r["postings"]) for r in load("jobs_systems.csv")) == fam == 192
    size = Counter()
    for r in load("jobs_systems.csv"):
        size[r["subfamily"]] += int(r["postings"])
    for r in load("jobs_systems_tools.csv"):
        assert int(r["subfamily_postings"]) == size[r["subfamily"]]
        assert 0 <= int(r["postings"]) <= size[r["subfamily"]]
    lines = {(r["subfamily"], r["measure"]): int(r["sentences"]) for r in load("jobs_systems_lines.csv")}
    for s in size:
        n, kw, syn, noperf = (lines[s, m] for m in ("sentences", "keyword table", "with synonyms",
                                                    "without 'performance'"))
        assert kw <= noperf <= syn <= n, s
    for r in load("jobs_systems_books.csv"):
        assert int(r["sentences"]) <= lines[r["subfamily"], "sentences"]


def test_synonyms_only_add():
    books = {(r["subfamily"], r["rule"], r["book"]): int(r["sentences"]) for r in load("jobs_systems_books.csv")}
    for (s, rule, b), k in books.items():
        if rule == "keyword table":
            assert books.get((s, "with synonyms", b), 0) >= k, (s, b)


def test_synonym_table():
    out2 = (HERE / "outputs/s02_keywords.txt").read_text(encoding="utf8")
    out3 = (HERE / "outputs/s03_synonyms.txt").read_text(encoding="utf8")
    assert "infrastructure and platforms               437      23%    11%     0%     3%" in out2
    assert "infrastructure and platforms          23% > 52%" in out3        # the cure moves it
    syn = load("systems_synonyms.csv")
    assert len(syn) == 25 and {r["book"] for r in syn} == {"7", "8", "10"}
    assert all(re.search(r"\b\d+ [A-Z]", r["chapter"]) for r in syn)


def test_sub_family_and_go():
    mod = derive_module()
    assert mod.sub_family("Software Engineer, Kernels/CUDA (C++)").startswith("kernels")
    assert mod.sub_family("Performance Engineer, Inference Systems").startswith("kernels")  # first match
    assert mod.sub_family("Staff+ Software Engineer, Storage + Transfer").startswith("infrastructure")
    go = re.compile(mod.GO)
    assert go.search("python, go and rust") and not go.search("go deep on a problem")
    assert not go.search("a go/no-go decision") and not go.search("the go-to person")


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    mod = derive_module()
    for name in ("keyword_books.csv", "systems_synonyms.csv"):
        (tmp_path / name).write_text((DATA / name).read_text())
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    for name in TABLES:
        assert (tmp_path / name).read_text() == (DATA / name).read_text(), name


@pytest.mark.reference
def test_empty_synonyms_mutant(tmp_path):
    """With an empty synonym table, coverage falls back to the failure's keyword table."""
    if not CACHE.exists():
        pytest.skip("no download cache")
    mod = derive_module()
    (tmp_path / "keyword_books.csv").write_text((DATA / "keyword_books.csv").read_text())
    (tmp_path / "systems_synonyms.csv").write_text("term,pattern,book,chapter\n")
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    lines = {(r["subfamily"], r["measure"]): r["sentences"] for r in load("jobs_systems_lines.csv", tmp_path)}
    for (s, m), k in lines.items():
        if m == "with synonyms":
            assert k == lines[s, "keyword table"], s
    assert not load("jobs_systems_rescue.csv", tmp_path)
