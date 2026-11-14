"""What chapter 22's steps claim, as properties: every derived row is our own; the audit, the
runs and the checklist cover the same 36 projects; the runs add up; the counting audit calls every
project tested while the run does not pass them all (the failure); the score's components are those
of the tables. A mutant score that counts test files instead of runs reproduces the failure. The
static counts and the checklist are rebuilt from this working tree's project folders (reference:
they hold at the audited commit only)."""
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
TABLES = ["record_audit.csv", "record_runs.csv", "record_checklist.csv"]


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def load(name):
    return list(csv.DictReader((DATA / name).open(encoding="utf8")))


def module(name):
    sys.path.insert(0, str(HERE / "derive"))
    spec = importlib.util.spec_from_file_location(name, HERE / "derive" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tables_are_own():
    for name in TABLES:
        rows = load(name)
        assert rows and all(r["ledger"] == "own" for r in rows), name


def test_tables_cover_same_projects():
    audit = {r["chapter"] for r in load("record_audit.csv")}
    runs = {r["chapter"] for r in load("record_runs.csv")}
    check = Counter(r["chapter"] for r in load("record_checklist.csv"))
    assert len(audit) == 36 and audit == runs == set(check)
    assert set(check.values()) == {5}
    assert {r["commit"] for r in load("record_runs.csv")} == {"d02d6fa"}


def test_runs_add_up():
    runs = load("record_runs.csv")
    assert sum(int(r["passed"]) for r in runs) == 1515
    assert sum(int(r["deselected"]) for r in runs) == 297
    assert Counter(r["status"] for r in runs) == {"passed": 35, "time limit": 1}
    for r in runs:
        if r["status"] == "passed":
            assert int(r["failed"]) == int(r["errors"]) == 0 and int(r["passed"]) > 0
    audit = load("record_audit.csv")
    for r in audit:
        assert int(r["steps_with_seed"]) <= int(r["steps"])
        assert int(r["outputs_naming_machine"]) <= int(r["outputs"])
        assert int(r["outputs"]) == int(r["steps"]) > 0, r["chapter"]   # one output per numbered step
        assert int(r["reference_tests"]) <= int(r["test_functions"])


def test_counting_mutant():
    s2, s5 = step("s02_count.py"), step("s05_score.py")
    tested = sum(s2["checks"]["tested"](r) for r in s2["rows"])
    passing = sum(v[0] for v in s5["score"].values())
    assert tested == 36 and passing == 35            # the failure: counting overstates by one
    assert sorted(Counter(map(sum, s5["score"].values())).items()) == [(2, 4), (3, 28), (4, 4)]
    assert all(v[4] == 0 for v in s5["score"].values())


def test_patterns():
    audit, check = module("audit_record"), module("checklist")
    assert re.search(audit.MACHINE, "torch 2.14.0+cpu", re.I)
    for line in ("NumPy 2.2.6", "1 thread(s): digest", "threads      1", "kernels      AVX2"):
        assert re.search(audit.MACHINE, line, re.I), line
    for line in ("1.5 h  machine 3 fails", "machines return peroxide", "one thread, batch 1",
                 "ours     1.0562  torch     1.0562", "$ python steps/s15_threads.py"):
        assert not re.search(audit.MACHINE, line, re.I), line     # the first versions' false hits
    assert [bool(re.match(audit.STEP, n)) for n in ("s07_router.rs", "s06_under_timeout.sh", "sweep.py")] \
        == [True, True, False]
    assert not re.search(audit.SEED, "rng = np.random.default_rng(15)", re.I)   # the word, not the practice
    assert re.search(check.ITEMS["training details"][1], "lr = 3e-4", re.I)
    assert not re.search(check.OUTSIDE, "data = make_corpus()")


@pytest.mark.reference
def test_static_counts_match_tree():
    audit = module("audit_record")
    for r in load("record_audit.csv"):
        got = audit.static(ROOT / "code" / r["slug"] / r["chapter"])
        for k, v in got.items():
            assert str(v) == r[k], (r["chapter"], k)
