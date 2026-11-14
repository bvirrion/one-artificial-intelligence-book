"""What chapter 19's steps claim, as properties: every derived row cites the ledger; the team
tables add up to the 133 research postings of chapter 17's families; covered and uncovered
sentences add up; no part exceeds its whole. A mutant that classifies by title family alone
puts all of Cohere's 'Member of Technical Staff' postings in one bucket, which the text splits.
The derived tables are rebuilt from the cache where it exists (reference: CI has none)."""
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
TABLES = ["jobs_teams.csv", "jobs_departments.csv", "jobs_team_margins.csv", "jobs_team_keywords.csv",
          "jobs_team_lines.csv", "jobs_gaps.csv", "jobs_duties.csv", "jobs_levels.csv", "jobs_years.csv"]
CACHE = ROOT / ".data-cache/industry/jobs_cohere_2026-11-13.json"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name, base=DATA):
    return list(csv.DictReader((base / name).open(encoding="utf8")))


def derive_module():
    spec = importlib.util.spec_from_file_location("derive_teams", HERE / "derive" / "derive_teams.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tables_cite_ledger():
    ids = set(re.findall(r"^\| (F\d+) \|", LEDGER.read_text(encoding="utf8"), re.M))
    for name in TABLES:
        rows = load(name)
        assert rows and all(set(r["ledger"].split(";")) <= ids for r in rows), name


def test_tables_add_up():
    fam = sum(int(r["postings"]) for r in load("jobs_families.csv")
              if r["family"] in ("research scientist", "research engineer"))
    teams = load("jobs_teams.csv")
    assert sum(int(r["postings"]) for r in teams) == fam == 133
    assert sum(int(r["postings"]) for r in load("jobs_departments.csv")) == 133
    for name in ("jobs_team_margins.csv", "jobs_levels.csv", "jobs_years.csv"):
        assert sum(int(r["postings"]) for r in load(name)) == 133, name
    s2 = step("s02_text.py")
    team = dict(zip(s2["TEAMS"], s2["team"], strict=True))
    assert sum(team.values()) == 133
    size = {r["team"]: int(r["team_postings"]) for r in load("jobs_team_keywords.csv")}
    assert size == team
    for r in load("jobs_team_keywords.csv") + load("jobs_duties.csv"):
        assert int(r["postings"]) <= int(r["team_postings"])
    lines = {(r["team"], r["measure"]): int(r["lines"]) for r in load("jobs_team_lines.csv")}
    gaps = Counter()
    for r in load("jobs_gaps.csv"):
        gaps[r["team"]] += int(r["lines"])
    for t in team:
        assert gaps[t] == lines[t, "lines"] - lines[t, "covered"]
        assert lines[t, "keyword, no book"] <= gaps[t]


def test_title_family_mutant():
    rows = load("jobs_teams.csv")
    mts = [r for r in rows if r["title_words"] == "member of technical staff"]
    assert {r["family"] for r in mts} == {"research engineer"}           # the failure: one bucket
    assert len({r["text_team"] for r in mts}) >= 4                       # the text: several jobs
    mod = derive_module()
    assert mod.title_team("Member of Technical Staff") == "none"
    assert mod.title_team("Research Engineer, Pre-training") == "pretraining"
    assert mod.title_team("Researcher, Training") == "none"


def test_text_rule():
    mod = derive_module()
    p = {"text": {"required": "experience with reinforcement learning and reward models",
                  "preferred": "", "unmarked": "", "other": "build rl environments; run evals"}}
    assert mod.text_team(p) == "post-training" and mod.margin(p) == "3-4"
    p["text"]["other"] = "kernels and clusters"
    assert mod.text_scores(p)["infrastructure"] == 2


@pytest.mark.reference
def test_derived_match_cache(tmp_path):
    if not CACHE.exists():
        pytest.skip("no download cache")
    mod = derive_module()
    (tmp_path / "keyword_books.csv").write_text((DATA / "keyword_books.csv").read_text())
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    for name in TABLES:
        assert (tmp_path / name).read_text() == (DATA / name).read_text(), name
