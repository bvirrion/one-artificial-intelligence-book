"""What ch. 6 relies on, checked in CI on a small world: the steps' acceptance test passes on a clean service and
fails on each planted mutant and on a stale store, a schema breach answers 422, and a client timeout bounds a call
to a service that never answers."""
import hashlib
import socket
import time
import urllib.error
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import CATEGORICAL, Registry, ScoringService, batch_features, payload, post, serve
from lab.shopworld import events, make_world

HERE = Path(__file__).resolve().parents[1]
VIEWS = ["card_orders_24h", "card_declined_1h"]


def acceptance_function():
    """The acceptance function of the last step, without running the step's script."""
    src = (HERE / "steps" / "s11_green.py").read_text(encoding="utf8")
    start, end = src.index("def acceptance("), src.index("\nw = make_world(")
    ns = {"time": time, "urllib": urllib, "np": np, "post": post}
    exec(src[start:end], ns)  # noqa: S102 - our own file
    return ns["acceptance"]


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    root = tmp_path_factory.mktemp("ch06")
    w = make_world(seed=1, days=60, users=3_000, volume=120.0)
    store = FeatureStore(root / "fs")
    store.register(FeatureView("card_orders_24h", "card_id", 86_400))
    store.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
    store.ingest(events(w))
    o = w.orders
    X = batch_features(o, store, VIEWS)
    train = (o.day < 45).to_numpy()
    model = lgb.LGBMClassifier(n_estimators=40, num_leaves=15, n_jobs=1, deterministic=True,
                               force_col_wise=True, verbose=-1, random_state=0)
    model.fit(X[train], o.is_fraud.to_numpy()[train])
    manifest = {"weights": hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()[:12],
                "features": {v: 1 for v in VIEWS}, "columns": list(X.columns), "threshold": 0.3}
    reg = Registry(root / "reg")
    reg.promote("m", reg.register("m", model, manifest), store)
    day = o[o.day == 50]
    orders = [payload(r) for _, r in day.iterrows()]
    booster, m = reg.load("m", 1)
    expected = booster.predict(batch_features(day, store, VIEWS)[m["columns"]]).tolist()
    schema = {"amount": (0.0, float(o.amount.max()))}
    schema.update({c: list(v) for c, v in CATEGORICAL.items()})
    return dict(w=w, root=root, store=store, reg=reg, orders=orders, expected=expected, schema=schema)


def run(shop, store=None, orders=None, **kwargs):
    acceptance = acceptance_function()
    svc = ScoringService(shop["reg"], "m", store or shop["store"], schema=shop["schema"], **kwargs)
    server = serve(svc, 0)  # port 0: any free port, never one a client holds
    try:
        return acceptance(f"http://127.0.0.1:{server.server_port}", orders or shop["orders"], shop["expected"], budget_ms=1e9)
    finally:
        server.shutdown()
        server.server_close()


def test_clean_service_passes(shop):
    assert run(shop) == []


@pytest.mark.parametrize("fault", ["utc_hour", "leaky_window"])
def test_planted_faults_fail(shop, fault):
    failures = run(shop, fault=fault)
    assert len(failures) > len(shop["orders"]) // 2


def test_stale_store_and_cents_fail(shop):
    stale = FeatureStore(shop["root"] / "stale", refresh_s=3_600)
    for view in shop["store"].views.values():
        stale.register(view)
    stale.ingest(events(shop["w"]))
    assert run(shop, store=stale)
    cents = [{**o, "amount": o["amount"] * 100} for o in shop["orders"]]
    failures = run(shop, orders=cents)
    assert any("status 422" in f for f in failures)


def test_no_service_and_timeout(shop):
    acceptance = acceptance_function()
    with pytest.raises(SystemExit, match="ACCEPTANCE FAILED"):
        acceptance("http://127.0.0.1:38564", shop["orders"][:1], shop["expected"][:1])
    silent = socket.create_server(("127.0.0.1", 0))
    try:
        t0 = time.perf_counter()
        with pytest.raises((TimeoutError, urllib.error.URLError)):
            post(f"http://127.0.0.1:{silent.getsockname()[1]}/score", shop["orders"][0], timeout=0.5)
        assert time.perf_counter() - t0 < 3
    finally:
        silent.close()
