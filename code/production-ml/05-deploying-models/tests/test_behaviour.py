"""What ch. 5 relies on, checked in CI on a small world: the registry numbers versions and keeps the same weights
under one number, aliases move and roll back, and a promotion refuses a model whose feature versions are not served."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from lab.featurestore import FeatureStore, FeatureView

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def registry_class(step):
    """The Registry class of a step, without running the step's script."""
    src = (STEPS / step).read_text(encoding="utf8")
    start, end = src.index("class Registry:"), src.index("\nreg = Registry(")
    ns = {"json": __import__("json"), "Path": Path, "lgb": lgb}
    exec(src[start:end], ns)  # noqa: S102 - our own file
    return ns["Registry"]


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = (X.a > 0.5).astype(int)
    return lgb.LGBMClassifier(n_estimators=5, verbose=-1, n_jobs=1).fit(X, y)


def test_versions_aliases_rollback(tmp_path, model):
    reg = registry_class("s10_rollback.py")(tmp_path)
    m1 = {"weights": "aaa", "features": {"v": 1}}
    m2 = {"weights": "bbb", "features": {"v": 1}}
    assert reg.register("r", model, m1) == 1 and reg.register("r", model, m1) == 1
    assert reg.register("r", model, m2) == 2 and list(reg.versions("r")) == [1, 2]
    reg.set_alias("r", "production", 1)
    reg.set_alias("r", "production", 2)
    assert reg.aliases("r")["production"] == {"version": 2, "previous": 1}
    reg.rollback("r")
    assert reg.resolve("r", "production") == 1
    booster, m = reg.load("r", 2)
    assert m == m2 and isinstance(booster, lgb.Booster)


def test_promotion_refuses_unserved_version(tmp_path, model):
    reg = registry_class("s11_gate.py")(tmp_path / "reg")
    n = reg.register("r", model, {"weights": "aaa", "features": {"v": 1}})
    store = FeatureStore(tmp_path / "fs")
    store.register(FeatureView("v", "card_id", 3600))
    reg.promote("r", n, store)
    assert reg.resolve("r", "production") == n
    store.register(FeatureView("v", "card_id", 3600, kind="any", version=2))
    with pytest.raises(ValueError, match="not promoted"):
        reg.promote("r", n, store, alias="next")
