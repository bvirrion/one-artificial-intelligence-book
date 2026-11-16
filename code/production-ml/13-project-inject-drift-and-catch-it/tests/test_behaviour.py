"""What ch. 13 relies on, checked in CI without training a model: the acceptance test
fails a set for a missed fault, a late one, a page on the harmless change or too many
false pages; the stale store and the slow dependency change only the days and the share
they should; the schema and the parity check read zero on clean data and one on a broken
column; the band and the page count behave as the chapter says; and the chance rule
discounts a noisy detector."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def definitions(step):
    """A step's imports, functions and upper-case constants, without its runs: a
    constant that needs a run is skipped."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    space = {}
    for node in tree.body:
        names = [e for t in getattr(node, "targets", []) for e in getattr(t, "elts", [t])]
        upper = isinstance(node, ast.Assign) and all(
            isinstance(e, ast.Name) and e.id.isupper() for e in names)
        if upper or isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            try:
                exec(compile(ast.Module([node], []), step, "exec"), space)
            except (NameError, KeyError):
                pass  # built from the model or the runs
    return space


S = definitions("s08_set")


def orders(days=(150, 151, 152, 153), n=50, seed=0):
    rng = np.random.default_rng(seed)
    day = np.repeat(days, n)
    return pd.DataFrame({
        "day": day, "amount": rng.uniform(5, 500, len(day)), "n_items": rng.integers(1, 5, len(day)),
        "account_age_days": rng.uniform(10, 900, len(day)), "card_age_days": rng.uniform(10, 900, len(day)),
        "hour_local": rng.integers(0, 24, len(day)), "coupon": rng.integers(0, 2, len(day)),
        "device": "mobile", "category": S["CATEGORIES"][0]})


def test_acceptance():
    budget = {f: b for f, b in S["BUDGET"].items() if b is not None}
    verdict, reasons = S["accept"](budget, False, 0.5)
    assert verdict == "PASS" and not reasons
    late = dict(budget, concept=budget["concept"] + 1)
    assert S["accept"](late, False, 0.5)[0] == "FAIL"
    assert S["accept"](dict(budget, ring=None), False, 0.5)[0] == "FAIL"
    assert S["accept"](budget, True, 0.5)[0] == "FAIL"
    assert S["accept"](budget, False, 1.5)[0] == "FAIL"


def test_stale_store():
    o = orders()
    out = S["stale"](o, 152)
    before = o.day < 152
    assert (out[before].account_age_days == o[before].account_age_days).all()
    late = o.day == 153
    v = o[late].account_age_days - 1
    assert np.allclose(out[late].account_age_days, np.where(v < 0, -1.0, v))


def test_slow_dependency():
    o = orders(days=tuple(range(150, 160)), n=2_000)
    out = S["slow"](o, 152, days=2, share=0.4)
    hit = out.account_age_days == 0
    assert not hit[(o.day < 152) | (o.day >= 154)].any()
    assert abs(hit[o.day.between(152, 153)].mean() - 0.4) < 0.03


def test_schema_and_parity():
    o = orders()
    assert (S["schema"](o).dropna() == 0).all()
    bad = o.copy()
    bad["card_age_days"] = np.nan
    assert (S["schema"](bad).dropna() == 1).all()
    assert (S["parity"](o, o, n=760).dropna() == 0).all()
    moved = o.copy()
    moved["amount"] = moved.amount * 100
    assert (S["parity"](moved, o, n=760).dropna() == 1).all()


def test_band_and_pages():
    ref = pd.Series([-1.0, 1.0] * 30)  # mean 0, standard deviation 1.008
    v = pd.Series([0.0, 3.5, -3.5, 2.9])
    assert S["band"](v, ref).tolist() == [False, True, True, False]
    fire = pd.Series([False, True, True, False, True, True, True])
    assert S["pages"](fire).sum() == 2


def test_chance_rule():
    rate = 0.132  # the per-input tests' share of clean days firing
    assert round(1 - (1 - rate) ** 15, 2) == 0.88 and 1 - (1 - 0.003) ** 15 < 0.10
