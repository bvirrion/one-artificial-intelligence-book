"""What ch. 12 relies on, checked in CI: the identity between FPR, TPR, precision and the
base rate holds for any rule; the parity thresholds block equal shares; the randomised
rule of equalised odds gives both groups the same expected FPR, and a TPR on or just
above the lead group's; the bootstrap interval holds its point and narrows with the
group's size; the postcode is a proxy of the region in the generated shop; and the
model card refuses an empty field."""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))


def definitions(step, **names):
    """A step's imports, constants, functions and classes, without its run, with the
    arrays its functions read given as `names`."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)
    tree.body = [n for n in tree.body if isinstance(n, keep)
                 and not (isinstance(n, ast.Assign) and not all(
                     isinstance(t, ast.Name) and t.id.isupper() and t.id != "X"
                     for t in n.targets))]  # X is the shop's features, built from its run
    space = dict(names)
    exec(compile(tree, step, "exec"), space)
    return space


def toy(n=40_000, seed=0):
    """Two groups with different base rates and one score that is informative in both."""
    rng = np.random.default_rng(seed)
    region = np.where(rng.random(n) < 0.6, "A", "B")
    y = rng.random(n) < np.where(region == "A", 0.02, 0.04)
    p = 1 / (1 + np.exp(-(rng.normal(size=n) + 3 * y - 4)))
    day = rng.integers(0, 365, n)
    return dict(p=p, y=y, region=region, amount=np.full(n, 50.0), val=day < 180,
                test=day >= 180)


def test_identity_holds_for_any_rule():
    rng = np.random.default_rng(1)
    for _ in range(5):
        y, block = rng.random(5000) < 0.1, rng.random(5000) < 0.2
        p, fpr, tpr, ppv = y.mean(), block[~y].mean(), block[y].mean(), y[block].mean()
        assert fpr == pytest.approx(p / (1 - p) * (1 - ppv) / ppv * tpr)


def test_parity_thresholds_block_equal_shares():
    T = toy()
    S = definitions("s03_parity", **T)
    share = 0.03
    g = {r: float(np.quantile(T["p"][T["region"] == r], 1 - share)) for r in ("A", "B")}
    block = S["per_region"](g)
    for r in ("A", "B"):
        assert block[T["region"] == r].mean() == pytest.approx(share, abs=0.001)


def test_randomised_rule_equalises_expected_rates():
    T = toy()
    S = definitions("s04_odds", **T)
    rule = S["odds_rule"](T["val"])
    point = {}
    for r, (g, lam) in rule.items():
        m = T["val"] & (T["region"] == r)
        flag = T["p"] >= g
        point[r] = (lam * flag[m & ~T["y"]].mean(), lam * flag[m & T["y"]].mean())
    lead = next(r for r, (_, lam) in rule.items() if lam == 1.0)
    other = "B" if lead == "A" else "A"
    assert point[other][0] == pytest.approx(point[lead][0], rel=1e-9)  # the same FPR
    # the TPR on or just above the lead's: the grid's nearest point on or above the ray
    assert point[lead][1] <= point[other][1] <= 1.05 * point[lead][1]


def test_interval_holds_point_and_narrows():
    T = toy()
    S = definitions("s02_disaggregate", **T)
    block = T["p"] >= 0.3
    widths = []
    for n in (2000, 20_000):
        rows = np.zeros(len(block), bool)
        rows[:n] = True
        point, (lo, hi) = S["interval"](block, rows, n=100)
        assert np.all(lo[:4] <= point[:4]) and np.all(point[:4] <= hi[:4])
        widths.append(hi[2] - lo[2])
    assert widths[1] < widths[0] / 2


def test_postcode_is_a_proxy_and_inputs_are_not():
    import fairkit as F
    from sklearn.metrics import roc_auc_score
    is_b = F.region == "B"
    assert roc_auc_score(is_b, F.o.postcode // 10_000) > 0.95
    assert abs(roc_auc_score(is_b, F.X.amount) - 0.5) < 0.02


def test_card_refuses_an_empty_field():
    S = definitions("s10_cards")
    assert [k for k, v in S["WRITTEN"].items() if not v] == ["review"]
    assert {"owner", "intended use", "out of scope", "sensitive attribute"} <= set(S["WRITTEN"])
