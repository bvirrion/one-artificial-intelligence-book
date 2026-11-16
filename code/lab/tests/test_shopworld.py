"""lab.shopworld: the generated shop is seeded, and each planted shift is the kind its name says."""
import numpy as np
import pandas as pd
import pytest
from lab import shopworld as sw


@pytest.fixture(scope="module")
def base():
    return sw.make_world(0, days=120, knobs={"drift": 0}).orders


def test_seeded_and_sized(base):
    again = sw.make_world(0, days=120, knobs={"drift": 0}).orders
    pd.testing.assert_frame_equal(base, again)
    assert 60_000 < len(base) < 100_000 and 0.012 < base.is_fraud.mean() < 0.03
    assert base.ts.is_monotonic_increasing and base.order_id.tolist() == list(range(len(base)))
    assert set(base.device) == set(sw.DEVICES) and set(base.region) == set(sw.REGIONS)


def test_local_time_and_days(base):
    hour_utc = (base.ts // 3600) % 24
    assert ((hour_utc + sw.OFFSET_HOURS) % 24 == base.hour_local).all()
    assert (((base.ts / 3600 + sw.OFFSET_HOURS) // 24).astype(int) == base.day).all()


def test_labels_arrive_late(base):
    cb = base[base.chargeback == 1]
    delay = cb.label_day - (base.loc[cb.index, "ts"] / 3600 + sw.OFFSET_HOURS) / 24
    assert delay.min() >= 2 - 1e-4 and delay.max() <= 60 + 1e-4
    w = sw.World(base, 0, 120)
    known = [w.labels_known_at(d).sum() for d in (30, 60, 90, 200)]
    assert known == sorted(known) and known[-1] == base.chargeback.sum()
    assert base.loc[base.is_fraud == 1, "chargeback"].mean() < 1 and base.loc[base.is_fraud == 0, "chargeback"].sum() > 0


def test_covariate_shift_keeps_p_fraud_given_device(base):
    cov = sw.make_world(0, days=120, knobs={"drift": 0, "covariate": (0, 1.0)}).orders
    assert cov.device.value_counts(normalize=True)["desktop"] < 0.1
    for d in ("app", "mobile"):
        a, b = base[base.device == d].is_fraud.mean(), cov[cov.device == d].is_fraud.mean()
        assert abs(a - b) < 0.35 * a


def test_label_shift_multiplies_fraud_only(base):
    lab = sw.make_world(0, days=120, knobs={"drift": 0, "label": (0, 2.5)}).orders
    assert 2.0 < lab.is_fraud.mean() / base.is_fraud.mean() < 3.0
    f0, f1 = base[base.is_fraud == 1], lab[lab.is_fraud == 1]
    assert abs(f0.ship_bill_mismatch.mean() - f1.ship_bill_mismatch.mean()) < 0.06


def test_concept_shift_moves_fraud_profile_not_inputs(base):
    con = sw.make_world(0, days=120, knobs={"drift": 0, "concept": (0, 0.8)}).orders
    assert con[con.is_fraud == 1].ship_bill_mismatch.mean() < 0.5 * base[base.is_fraud == 1].ship_bill_mismatch.mean()
    assert abs(con.ship_bill_mismatch.mean() - base.ship_bill_mismatch.mean()) < 0.015


def test_ring_and_card_testing():
    o = sw.make_world(0, days=60, knobs={"ring": (20, 10, 1.0), "card_testing": (40, 3)}).orders
    ring = o[o.kind == 2]
    assert ring.day.between(20, 30).all() and ring.device_id.nunique() <= 5 and ring.postcode.nunique() <= 3
    test = o[o.kind == 3]
    assert len(test) > 300 and (test.amount <= 2).all() and test.day.between(40, 43).all()


def test_faults():
    o = sw.make_world(1, days=30).orders
    assert (sw.inject(o, "cents", 10).loc[o.day >= 10, "amount"] == o.loc[o.day >= 10, "amount"] * 100).all()
    dj = sw.inject(o, "dropped_join", 0)
    assert (dj.loc[dj.region == "B", "account_age_days"] == -1).all()
    assert dj.loc[dj.region == "A"].equals(o[o.region == "A"])
    assert "electronic" in set(sw.inject(o, "renamed_category", 0).category)
    assert len(sw.inject(o, "duplicates", 0)) > len(o)
    with pytest.raises(ValueError):
        sw.inject(o, "nope", 0)


def test_events_hold_every_order():
    w = sw.make_world(2, days=10)
    ev = sw.events(w)
    orders = ev[ev.kind == "order"]
    assert len(orders) == len(w.orders) and ev.ts.is_monotonic_increasing
    assert (ev.kind == "declined").sum() > 0 and (ev.kind == "login").sum() >= len(w.orders)


def test_demand_promotion_nudge():
    d = sw.demand_panel(0, stores=3, items=10, days=400)
    assert len(d) == 3 * 10 * 400 and (d.units >= 0).all()
    assert d[d.promo == 1].units.mean() > d[d.promo == 0].units.mean()
    late = d[d.launch_day > 0]
    assert late.empty or (late[late.day < late.launch_day].units == 0).all()
    p = sw.promotion_panel(0, selection=3.0)
    g = p.groupby("market").first()
    assert p.attrs["true_effect"] == 0.08 and g[g.treated == 1].past_growth.mean() > g[g.treated == 0].past_growth.mean()
    n = sw.nudge_trial(0)
    assert n[n.Z == 1].D.mean() > n[n.Z == 0].D.mean() + 0.1 and n.attrs["true_effect"] == 4.0
    assert np.isfinite(n.Y).all()
