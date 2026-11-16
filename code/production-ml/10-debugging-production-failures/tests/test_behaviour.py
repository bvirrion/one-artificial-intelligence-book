"""What ch. 10 relies on, checked in CI: the bisection finds the first bad change in at
most ceil(log2 n) replays; the parity check reports only the inputs and regions that
differ; version 2's helper exports region A only; the latency model is deterministic and
a stall moves the read's tail, not its median; a read with a deadline returns its default
from a store that never answers; and the cost counts both kinds of error."""
import ast
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import debugging as D  # noqa: E402


def definitions(step):
    """A step's imports, constants, functions and classes, without its run."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)
    tree.body = [n for n in tree.body if isinstance(n, keep)
                 and not (isinstance(n, ast.Assign) and not all(
                     isinstance(t, ast.Name) and (t.id.isupper() or t.id == "params")
                     for t in n.targets))]
    space = {}
    exec(compile(tree, step, "exec"), space)
    return space


def test_bisection_finds_first_bad_change_in_log_replays():
    S = definitions("s04_bisect")
    n = len(S["CHANGES"])
    o = pd.DataFrame({"region": ["B"] * 4})
    rows = np.ones(4, bool)
    for culprit in range(1, n + 1):
        calls = []

        def bad(k, *args, culprit=culprit, calls=calls):
            calls.append(k)
            return k >= culprit

        S["bad"] = bad
        S["pipeline"] = lambda frame, version=1: frame
        model = type("M", (), {"predict_proba": lambda self, X: np.ones((len(X), 2))})()
        S["print"] = lambda *a, **k: None
        assert S["bisect"](o, model, rows) == culprit
        assert len(calls) <= math.ceil(math.log2(n))


def test_parity_reports_only_differing_inputs():
    S = definitions("s06_case2")
    a = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0], "y": [1, 1, 1, 1]})
    b = pd.DataFrame({"x": [1.0, 2.0, np.nan, 5.0], "y": [1, 1, 1, 1]})
    region = np.array(["A", "A", "B", "B"])
    diff = S["parity"](a, b, region)
    assert list(diff) == ["x"] and diff["x"][:2] == [0.0, 0.5]


def test_version_two_helper_exports_region_a_only():
    orders = pd.DataFrame({"order_id": range(4), "region": ["A", "B", "A", "C"],
                           "account_age_days": 1.0, "card_age_days": 2.0})
    assert list(D.load_accounts_v2(orders).order_id) == [0, 2]
    assert len(D.load_accounts(orders, regions=("A", "B", "C"))) == 4


def test_latency_is_deterministic_and_a_stall_moves_the_tail():
    a, b = D.latency(True), D.latency(True)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    quiet = D.latency(False)
    assert abs(np.median(a["read"]) - np.median(quiet["read"])) < 0.1
    assert np.percentile(a["read"], 99) > 3 * np.percentile(quiet["read"], 99)


def test_deadline_returns_default_from_a_store_that_never_answers():
    S = definitions("s08_case4")
    store = S["StalledStore"]()
    assert S["read_feature"](store, "card", timeout=0.005) == -1.0
    assert S["read_feature"](store, "card", timeout=0.005, default=7.0) == 7.0
    store.ready.set()
    assert S["read_feature"](store, "card", timeout=0.005) == 0.0


def test_cost_counts_both_errors():
    block = np.array([True, True, False, False])
    y = np.array([0, 1, 1, 0])
    amount = np.array([10.0, 20.0, 30.0, 40.0])
    assert D.cost(block, y, amount) == 25 + 45
