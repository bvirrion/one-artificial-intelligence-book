"""lab.featurestore: windows are point in time, online equals offline when fresh, and staleness shows."""
import math

import numpy as np
import pandas as pd
import pytest
from lab.featurestore import FeatureStore, FeatureView

EV = pd.DataFrame({"ts": [100, 200, 300, 1_000, 1_050, 5_000],
                   "kind": ["order", "order", "declined", "order", "order", "order"],
                   "card_id": [1, 1, 1, 1, 2, 1], "amount": [10.0, 20.0, 0.0, 5.0, 7.0, 1.0]})


def store(tmp_path, **kw):
    fs = FeatureStore(tmp_path, **kw)
    fs.register(FeatureView("n", "card_id", 1_000))
    fs.register(FeatureView("spend", "card_id", 1_000, agg="sum", column="amount"))
    fs.register(FeatureView("dec", "card_id", 1_000, kind="declined"))
    fs.ingest(EV)
    return fs


def test_point_in_time_and_inclusive(tmp_path):
    fs = store(tmp_path)
    q = pd.DataFrame({"card_id": [1, 1, 1, 2], "ts": [200, 1_000, 1_250, 1_050]})
    h = fs.get_historical(q, ["n", "spend", "dec"])
    assert h.n.tolist() == [1, 2, 1, 0] and h.spend.tolist() == [10, 30, 5, 0] and h.dec.tolist() == [0, 1, 1, 0]
    inc = fs.get_historical(q, ["n"], include_current=True)
    assert inc.n.tolist() == [2, 3, 1, 1]


def test_online_matches_offline_when_fresh(tmp_path):
    fs = store(tmp_path)
    q = pd.DataFrame({"card_id": [1, 1, 2, 1], "ts": [150, 1_001, 2_000, 5_000]})
    h = fs.get_historical(q, ["n"]).n.to_numpy()
    assert np.array_equal(h, [fs.get_online(e, "n", t) for e, t in zip(q.card_id, q.ts, strict=True)])


def test_refresh_hides_recent_events(tmp_path):
    fs = store(tmp_path, refresh_s=500)
    assert fs.get_online(1, "n", 1_400) == 0      # window [400, 1400), visible up to 1000: order at 1000 unseen
    assert fs.get_online(1, "n", 1_600) == 1      # visible up to 1500: now it is seen
    assert store(tmp_path).get_online(1, "n", 1_400) == 1


def test_ttl_refuses_stale_store(tmp_path):
    fs = FeatureStore(tmp_path, ttl_s=1_000)
    fs.register(FeatureView("n", "card_id", 1_000))
    fs.ingest(EV[EV.ts < 1_000])                  # the feed stops after ts 300
    assert fs.get_online(1, "n", 1_200) == 1 and math.isnan(fs.get_online(1, "n", 1_400))


def test_versions_catalogue_materialise(tmp_path):
    fs = store(tmp_path)
    fs.register(FeatureView("n", "card_id", 1_000))                       # same definition: fine
    with pytest.raises(ValueError):
        fs.register(FeatureView("n", "card_id", 500))
    fs.register(FeatureView("n", "card_id", 500, version=2))
    assert set(fs.catalogue().name) == {"n", "spend", "dec"} and fs.catalogue().set_index("name").version["n"] == 2
    t = pd.read_csv(fs.materialise("n"))
    assert fs.materialise("n").name == "n_v2.csv" and t.n.tolist() == [1, 2, 1, 1, 1]
