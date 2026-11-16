"""lab.shopservice: the registry keeps versions and alias history, the served score equals the batch score, the
planted faults break that equality, and the schema answers 422."""
import hashlib
import socket

import lightgbm as lgb
import pytest
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import (
    CATEGORICAL,
    CHECKOUT,
    Registry,
    ScoringService,
    batch_features,
    get,
    hour_local,
    payload,
    post,
    serve,
)
from lab.shopworld import events, make_world

VIEWS = ["card_orders_24h"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("svc")
    w = make_world(seed=3, days=40, users=2_000, volume=80.0)
    store = FeatureStore(root / "fs")
    store.register(FeatureView("card_orders_24h", "card_id", 86_400))
    store.ingest(events(w))
    o = w.orders
    X = batch_features(o, store, VIEWS)
    train = (o.day < 30).to_numpy()
    model = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, n_jobs=1, deterministic=True,
                               force_col_wise=True, verbose=-1, random_state=0)
    model.fit(X[train], o.is_fraud.to_numpy()[train])
    weights = hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()[:12]
    manifest = {"weights": weights, "features": {"card_orders_24h": 1}, "columns": list(X.columns),
                "threshold": 0.5}
    reg = Registry(root / "reg")
    v = reg.register("m", model, manifest)
    reg.promote("m", v, store)
    day = o[o.day == 35].head(40)
    schema = {"amount": (0.0, float(o.amount.max()))}
    schema.update({c: list(values) for c, values in CATEGORICAL.items()})
    return dict(w=w, store=store, reg=reg, model=model, manifest=manifest, day=day, schema=schema, root=root)


def test_registry_idempotent_and_history(setup):
    reg, model, manifest = setup["reg"], setup["model"], setup["manifest"]
    assert reg.register("m", model, manifest) == 1 and list(reg.versions("m")) == [1]
    reg.set_alias("m", "staging", 1, "test")
    assert reg.resolve("m", "staging") == 1 and reg.resolve("m", "production") == 1
    with pytest.raises(KeyError):
        reg.resolve("m", "nope")


def test_promote_refuses_a_feature_version_mismatch(setup, tmp_path):
    other = FeatureStore(tmp_path)
    other.register(FeatureView("card_orders_24h", "card_id", 3_600, version=2))
    with pytest.raises(ValueError, match="not promoted"):
        setup["reg"].promote("m", 1, other)


def test_served_equals_batch_and_faults_break_it(setup):
    day, store, reg = setup["day"], setup["store"], setup["reg"]
    booster, m = reg.load("m", 1)
    want = booster.predict(batch_features(day, store, VIEWS)[m["columns"]])
    svc = ScoringService(reg, "m", store)
    got = [svc.score(payload(r))["score"] for _, r in day.iterrows()]
    assert got == want.tolist()
    for fault in ("utc_hour", "leaky_window"):
        bad = ScoringService(reg, "m", store, fault=fault)
        assert [bad.score(payload(r))["score"] for _, r in day.iterrows()] != got
    with pytest.raises(ValueError):
        ScoringService(reg, "m", store, fault="nope")


def test_http_health_score_and_422(setup, tmp_path):
    port = free_port()
    svc = ScoringService(setup["reg"], "m", setup["store"], log_path=tmp_path / "log.jsonl",
                         schema=setup["schema"])
    server = serve(svc, port)
    try:
        url = f"http://127.0.0.1:{port}"
        assert get(url + "/health") == {"status": "ok", "version": 1}
        order = payload(setup["day"].iloc[0])
        status, body = post(url + "/score", order)
        assert status == 200 and body["score"] == svc.score(order)["score"]
        status, body = post(url + "/score", {**order, "amount": -1.0})
        assert status == 422 and "amount" in body["error"]
        status, _ = post(url + "/nowhere", order)
        assert status == 404
    finally:
        server.shutdown()
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2


def test_hour_local_and_columns():
    assert hour_local(0) == 19 and list(hour_local([3_600 * 5, 3_600 * 29])) == [0, 0]
    assert len(CHECKOUT) == 10
