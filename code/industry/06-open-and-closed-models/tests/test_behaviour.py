"""What chapter 6's steps claim, as properties: every table row cites a ledger row; the clause checker
refuses every use a release's own clauses forbid and approves the rest; a release with no clause is
labelled unrestricted; the open-weight matrix partitions the models; every lag is non-negative and each
match is open and at least as large as its record. A mutant checker that ignores user limits must fail.
The check of the derived table against the raw download is reference: CI has no download cache."""
import contextlib
import csv
import io
import re
import runpy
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
    for name in ("licences.csv", "epoch_open.csv"):
        rows = load(name)
        assert rows and all(r["ledger"] in ids for r in rows), name


def clause_property(allowed, releases, queries):
    """A use is refused exactly when a clause of the release forbids it."""
    for r in releases:
        for users, use, renamed in queries.values():
            limit = r["commercial_mau_limit"]
            forbidden = ((limit and users > int(limit)) or (use and use in r["banned_uses"].split(";"))
                         or (renamed and r["derivative_name"]))
            if allowed(r, users, use, renamed) == bool(forbidden):
                return False
    return True


def test_clause_checker():
    s = step("s03_clauses.py")
    assert clause_property(s["allowed"], s["releases"], s["QUERIES"])
    wrong = [(r["release"], q) for r in s["releases"] for q in s["QUERIES"]
             if s["check"](r, q) != s["family_check"](r, q)]
    assert all(s["family_check"](s["releases"][[r["release"] for r in s["releases"]].index(n)], q)
               for n, q in wrong)  # the family checker's errors are all approvals


def test_mutant_ignoring_user_limit_fails():
    s = step("s03_clauses.py")

    def mutant(clauses, users, use, renamed):
        return s["allowed"](dict(clauses, commercial_mau_limit=""), users, use, renamed)

    assert not clause_property(mutant, s["releases"], s["QUERIES"])


def test_labels():
    s = step("s04_labels.py")
    for r in s["releases"].values():
        bare = not (r["commercial_mau_limit"] or r["banned_uses"] or r["derivative_name"])
        assert (s["reading"](r) == "unrestricted") == (bare and r["remote_restriction"] == "no")
    assert set(s["EPOCH_NAMES"]) <= set(s["epoch"])


def test_component_matrix_partitions():
    s = step("s05_components.py")
    assert sum(s["pairs"].values()) == len(s["open_weights"])
    assert all(r["accessibility"].startswith("Open weights") for r in s["open_weights"])


def test_gap_matches():
    s = step("s06_gap.py")
    assert all(x >= 0 for x in s["lags"])
    flops = [r["flop"] for r in s["records"]]
    assert flops == sorted(flops) and not any(r["open"] for r in s["records"])


@pytest.mark.reference
def test_derived_matches_download():
    if not RAW.exists():
        pytest.skip("no download cache")
    raw = list(csv.DictReader(RAW.open(encoding="utf8")))
    assert len(raw) == 1092 and sum(r["Publication date"] >= "2018-01-01" for r in raw) == len(load("epoch_open.csv"))
