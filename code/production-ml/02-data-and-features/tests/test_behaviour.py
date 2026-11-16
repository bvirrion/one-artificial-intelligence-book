"""What ch. 2 relies on, checked in CI: a same-day table leaks offline and not at checkout, the inclusive window is
never 0 in training, the store's offline and online reads agree when fresh, a refresh hides recent declines, and a
stalled store with a time to live answers missing instead of zero."""
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, n_jobs=1, deterministic=True,
              force_col_wise=True, verbose=-1, random_state=0)


@pytest.fixture(scope="module")
def world():
    return make_world(seed=0, days=150)


@pytest.fixture(scope="module")
def store(world, tmp_path_factory):
    fs = FeatureStore(tmp_path_factory.mktemp("fs"))
    fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
    fs.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
    fs.ingest(events(world))
    return fs


def test_same_day_table_leaks(world):
    o = world.orders
    y, train, test = o.is_fraud.values, (o.day < 100).values, (o.day >= 115).values
    daily = o.groupby(["card_id", "day"]).size().rename("n").reset_index()
    same = o[["card_id", "day"]].merge(daily, on=["card_id", "day"], how="left").n.to_numpy()
    prev = o[["card_id", "day"]].merge(daily.assign(day=daily.day + 1), on=["card_id", "day"],
                                       how="left").n.fillna(0).to_numpy()
    X = features(o).assign(n=same)
    m = lgb.LGBMClassifier(**PARAMS).fit(X[train], y[train])
    off = roc_auc_score(y[test], m.predict_proba(X[test])[:, 1])
    srv = roc_auc_score(y[test], m.predict_proba(X.assign(n=prev)[test])[:, 1])
    assert off > srv + 0.04


def test_inclusive_window_never_zero(world, store):
    inc = store.get_historical(world.orders, ["card_orders_24h"], include_current=True).card_orders_24h
    exc = store.get_historical(world.orders, ["card_orders_24h"]).card_orders_24h
    assert inc.min() == 1 and (exc == 0).mean() > 0.5 and (inc - exc == 1).all()


def test_online_equals_offline_when_fresh(world, store):
    q = world.orders.sample(300, random_state=0)
    off = store.get_historical(q, ["card_orders_24h", "card_declined_1h"]).to_numpy()
    on = np.array([[store.get_online(r.card_id, n, r.ts) for n in ("card_orders_24h", "card_declined_1h")]
                   for r in q.itertuples()])
    assert np.array_equal(off, on)


def test_refresh_hides_recent_declines(world):
    o, ev = world.orders, events(world)
    fs = FeatureStore(".", refresh_s=600)
    fs.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
    fs.ingest(ev)
    had = fs.get_historical(o, ["card_declined_1h"]).card_declined_1h > 0
    q = o[had.to_numpy()].head(400)
    seen = np.mean([fs.get_online(r.card_id, "card_declined_1h", r.ts) > 0 for r in q.itertuples()])
    assert 0.1 < seen < 0.7


def test_stalled_store_with_ttl_is_missing(world):
    ev = events(world)
    stall = int(world.orders.ts[world.orders.day >= 120].min())
    fs = FeatureStore(".", ttl_s=7_200)
    fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
    fs.ingest(ev[ev.ts < stall])
    late = world.orders[world.orders.day >= 121].head(50)
    assert all(math.isnan(fs.get_online(r.card_id, "card_orders_24h", r.ts)) for r in late.itertuples())
    with pytest.raises(ValueError):
        fs.register(FeatureView("card_orders_24h", "card_id", 43_200))
    assert isinstance(fs.catalogue(), pd.DataFrame)
