"""What chapter 24's steps claim, as properties: the series table has the outline's 70
projects (rebuilt from the outline: reference, as the outline may change); a role's lines are those above the threshold, weighted by their share; the best plan
is never below the greedy plan at any budget and never over its budget; the exact solution beats
every plan of the same size on a small instance checked by brute force; the acceptance test
accepts the plan and rejects the greedy mutant; a planted redundant project is caught."""
import contextlib
import csv
import importlib.util
import io
import itertools
import runpy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
DATA = ROOT / "data/industry"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_series_table():
    rows = list(csv.DictReader((DATA / "series_projects.csv").open(encoding="utf8")))
    assert len(rows) == 70 and {r["ledger"] for r in rows} == {"own"}
    assert sum(int(r["gpu_tier"]) for r in rows) == 4 and {r["pages"] for r in rows} == {"20"}


@pytest.mark.reference
def test_series_matches_outline(tmp_path):       # holds while the outline is unchanged
    spec = importlib.util.spec_from_file_location("series", HERE / "derive" / "series.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = tmp_path
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    assert (tmp_path / "series_projects.csv").read_text() == (DATA / "series_projects.csv").read_text()


def test_target_threshold():
    s3 = step("s03_target.py")
    n, lines = s3["target"]()
    assert n == 78 and len(lines) == 20 and min(lines.values()) >= 0.10
    assert list(lines.values()) == sorted(lines.values(), reverse=True)


def test_best_dominates_greedy():
    s7 = step("s07_marginal.py")
    for hours, g, b in s7["rows"]:
        assert b >= g - 1e-9, hours
    s6 = step("s06_budget.py")
    for budget in (40, 120, 200):
        plan, _ = s6["best"](s6["lines"], budget)
        assert sum(int(p["pages"]) * 2 for p in plan) <= budget


def test_exact_on_small_instance():
    s6 = step("s06_budget.py")
    covers = s6["covers"]
    lines = dict(list(s6["lines"].items())[:8])
    pool = [p for p in s6["projects"] if int(p["book"]) in (3, 6, 7, 9)]
    s6["projects"][:] = pool
    _, got = s6["best"](lines, 80)
    brute = max(sum(w for k, w in lines.items() if any(covers(p, k) for p in pair))
                for pair in itertools.combinations(pool, 2))
    assert abs(got - brute) < 1e-9


def test_acceptance_and_mutants():
    s9 = step("s09_acceptance.py")
    assert s9["ok_plan"] and not s9["ok_greedy"]
    s5, s8 = s9["s5"], s9["s8"]
    lines = [k for k in s8["lines"] if k != "python"]
    first = s8["plan"][0]
    twin = next(p for p in s5["projects"] if p["book"] == first["book"] and p is not first)
    planted = s8["plan"] + [twin]
    assert s5["redundant"](planted, lines)                # a second Book 3 project adds nothing


def test_published_only():
    s10 = step("s10_published.py")
    assert all(int(p["book"]) in s10["PUBLISHED"] for p in s10["plan"])
    assert {7, 12, 13, 14, 15, 20, 21, 22}.isdisjoint(s10["PUBLISHED"])
    assert sum(int(p["pages"]) * 2 for p in s10["plan"]) <= s10["budget"] == 240
    assert s10["share"] <= s10["s7"]["weight"](s10["full"])        # a smaller choice never covers more
    assert [f"B{p['book']} ch. {p['chapter']}" for p in s10["full"] if int(p["book"]) not in s10["PUBLISHED"]] \
        == s10["missing"] == ["B7 ch. 28", "B13 ch. 28"]
