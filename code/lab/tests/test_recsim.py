"""lab.recsim: a seeded world repeats itself; popularity is skewed and independent of taste; views follow taste;
items are never seen before their launch; examination falls with position; slates click more on liked items;
sessions carry their planted series."""
import numpy as np
from lab.recsim import CATEGORIES, examination, make_recsim


def small(**kw):
    return make_recsim(seed=3, users=400, items=300, days=60, **kw)


def test_seeded_and_shapes():
    a, b = small(), small()
    la, lb = a.log(), b.log()
    assert la.equals(lb) and np.array_equal(a.item_vec, b.item_vec)
    assert list(la.columns) == ["user", "item", "day", "ts", "purchased"] and la.ts.is_monotonic_increasing
    assert a.items().category.cat.categories.tolist() == list(CATEGORIES)
    assert not small(drift=0.0).log().equals(small(drift=0.0).log(seed=2))


def test_popularity_and_taste():
    w = small()
    log = w.log()
    count = np.bincount(log.item, minlength=w.n_items)
    top = np.sort(count)[::-1]
    assert top[:30].sum() > 0.3 * len(log)  # a tenth of the items take more than 30 % of views
    aff = w.affinity(log.user.to_numpy(), log.item.to_numpy()[:, None], log.day.to_numpy())[:, 0]
    rand = w.affinity(log.user.to_numpy(), np.random.default_rng(0).integers(0, w.n_items, (len(log), 1)))[:, 0]
    assert aff.mean() > rand.mean() + 0.3
    assert (log.day.to_numpy() >= w.launch[log.item.to_numpy()]).all()


def test_drift_and_utility():
    w = small(drift=1.0)
    users = np.arange(w.n_users)
    assert np.allclose(w.taste(users, 0), w.taste0) and np.allclose(w.taste(users, w.days), w.taste1)
    u = w.utility(users, np.arange(w.n_items))
    assert u.shape == (w.n_users, w.n_items) and 0 < u.min() and u.max() < 1


def test_slates():
    w = small()
    assert np.allclose(examination([0, 1, 3]), [1, 0.5, 0.25])
    users = np.repeat(np.arange(w.n_users), 10)
    best = np.argsort(-w.affinity(users[:: 10], np.arange(w.n_items)), axis=1)[:, :10].repeat(10, axis=0)
    worst = np.argsort(w.affinity(users[:: 10], np.arange(w.n_items)), axis=1)[:, :10].repeat(10, axis=0)
    good, bad = w.show(users, best), w.show(users, worst)
    assert good["click"].mean() > 2 * bad["click"].mean()
    ex = good["examined"].mean(axis=0)
    assert ex[0] > 0.95 and abs(ex[1] - 0.5) < 0.05 and ex[9] < 0.15
    assert (good["purchase"] <= good["click"]).all() and (good["returned"] <= good["purchase"]).all()


def test_sessions():
    w = small()
    s = w.sessions(2_000, length=6, p_series=1.0, p_complement=0.0, p_repeat=0.0)
    item = s.item.to_numpy().reshape(-1, 6)
    has = w.series_next[item[:, :-1]] >= 0
    assert has.any() and (item[:, 1:][has] == w.series_next[item[:, :-1]][has]).all()
