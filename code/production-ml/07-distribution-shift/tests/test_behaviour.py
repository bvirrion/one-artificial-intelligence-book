"""What ch. 7 relies on, checked in CI on a short shop: each scenario changes the factor its name says, the input
tests see the covariate shift and not the concept shift, and BBSE follows a label shift and misreads a concept
shift."""
import lightgbm as lgb
import numpy as np
import pytest
from lab.driftdetect import bbse, confusion, feature_tests, psi
from lab.shopworld import features, make_world

DAYS, START = 140, 90


def world(knobs):
    return make_world(seed=2, days=DAYS, users=8_000, volume=300.0, knobs={"drift": 0, **knobs})


@pytest.fixture(scope="module")
def fitted():
    o = world({}).orders
    X, y = features(o), o.is_fraud.to_numpy()
    train, ref = (o.day < 60).to_numpy(), o.day.between(60, 89).to_numpy()
    model = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, n_jobs=1, deterministic=True, force_col_wise=True,
                               verbose=-1, random_state=0).fit(X[train], y[train])
    p = model.predict_proba(X[ref])[:, 1]
    t = float(np.quantile(p, 0.985))
    return dict(model=model, Xref=X[ref], C=confusion(p >= t, y[ref]), t=t)


def after(knobs):
    o = world(knobs).orders
    now = (o.day >= START).to_numpy()
    return features(o)[now], o.is_fraud.to_numpy()[now]


def test_covariate_moves_device_not_concept(fitted):
    cov, _ = after({"covariate": (START, 1.0)})
    con, _ = after({"concept": (START, 1.0)})
    assert feature_tests(fitted["Xref"], cov).p["device"] < 1e-6
    assert psi(fitted["Xref"].device, cov.device) > 0.25
    assert psi(fitted["Xref"].device, con.device) < 0.01


def test_bbse_follows_label_and_misreads_concept(fitted):
    m, C, t = fitted["model"], fitted["C"], fitted["t"]
    Xl, yl = after({"label": (START, 3.0)})
    Xc, yc = after({"concept": (START, 1.0)})
    est_l = bbse(C, m.predict_proba(Xl)[:, 1] >= t)["prior_cur"][1]
    est_c = bbse(C, m.predict_proba(Xc)[:, 1] >= t)["prior_cur"][1]
    assert est_l > 2 * C.sum(axis=0)[1] and abs(est_l / yl.mean() - 1) < 0.35
    assert est_c < 0.6 * yc.mean()
