"""What ch. 19 relies on, checked in CI on small inputs: the simulator's clicks follow
the position-based model and the planted change; the features and their buckets; the
one-hot design; FTRL-Proximal's update against a hand computation; the single-slot
auctions; and GSP's slots, prices, reserve and indifference to a common factor."""
import ast
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lab.recsim import CATEGORIES

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import adshop  # noqa: E402  (the helper lives beside the steps)


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def test_impressions_follow_the_click_model():
    d = adshop.impressions(3_000, seed=5)
    ads = adshop.advertisers()
    q = pd.Index(CATEGORIES).get_indexer(d["query"])
    dev = pd.Index(adshop.DEVICES).get_indexer(d.device)
    a = adshop.attraction(ads, d.adv.to_numpy(), d.listing.to_numpy() % adshop.LISTINGS,
                          q, dev, d.hour.to_numpy())
    assert np.allclose(d.p / a, 1 / (d.pos + 1))  # examination 1/k of slot k
    assert (d.listing // adshop.LISTINGS == d.adv).all()
    assert set(d.pos) == {0, 1, 2} and d.click.isin([0, 1]).all()
    shifted = adshop.impressions(3_000, seed=5, drift=0.2)
    mine = (shifted.adv == adshop.PLANTED).to_numpy()
    assert np.allclose(shifted.p[mine] * 1.2, d.p[mine])
    assert np.allclose(shifted.p[~mine], d.p[~mine])


def test_auctions_and_true_rates():
    ctx, cand, listing, value = adshop.auctions(200, seed=6)
    ads = adshop.advertisers()
    q = pd.Index(CATEGORIES).get_indexer(ctx["query"])
    assert (ads.category[cand[:, :3]] == q[:, None]).all()
    assert (ads.category[cand[:, 3:]] != q[:, None]).all()
    assert all(len(set(row)) == 6 for row in cand)
    assert (listing // adshop.LISTINGS == cand).all() and (value > 0).all()
    t = adshop.true_ctr(ctx, cand, listing, drift=0.2)
    t0 = adshop.true_ctr(ctx, cand, listing)
    assert np.allclose(np.where(cand == adshop.PLANTED, t * 1.2, t), t0)


def test_features_and_buckets():
    space = functions("s02_hashing", {"features", "hashed"},
                      {"np": np, "zlib": zlib, "CATEGORIES": CATEGORIES,
                       "ads": adshop.advertisers()})
    d = pd.DataFrame({"query": ["books", "music"], "device": ["app", "mobile"],
                      "hour": [3, 23], "adv": [10, 10], "listing": [502, 517],
                      "pos": [0, 2]})
    f = space["features"](d)
    assert f.shape == (2, 8)
    assert list(f[0]) == ["adv=10", "query=books", "adv_query=10_books",
                          "same_category=yes", "listing=502", "pos=0", "device=app",
                          "hour=3"]
    assert f[1, 3] == "same_category=no"  # advertiser 10 sells books
    b = space["hashed"](f, 18)
    assert b[0, 0] == zlib.crc32(b"adv=10") % 2**18 == b[1, 0]
    assert (space["hashed"](f, 4) < 16).all()


def test_design():
    space = functions("s03_logreg", {"design"}, {"np": np, "sp": sp})
    m = space["design"](np.array([[1, 5, 7], [0, 5, 6]]), 3)
    assert m.shape == (2, 8)
    assert m.toarray().tolist() == [[0, 1, 0, 0, 0, 1, 0, 1], [1, 0, 0, 0, 0, 1, 1, 0]]


def test_ftrl_by_hand():
    space = functions("s04_ftrl", {"weights", "ftrl"}, {"np": np})
    rows, y = np.array([[0, 1], [1, 2]]), np.array([1, 0])
    w, loss = space["ftrl"](rows, y, 0.0, alpha=0.5, beta=1.0, l2=0.0, bits=2)
    # first row: weights 0, p = 1/2, g = -1/2; sigma = sqrt(1/4)/0.5 = 1; z = -1/2, n = 1/4
    assert math.isclose(loss[0], math.log(2))
    w1 = 0.5 / ((1 + math.sqrt(0.25)) / 0.5)  # -z / ((beta + sqrt(n)) / alpha)
    assert math.isclose(w1, 1 / 6)
    p2 = 1 / (1 + math.exp(-w1))  # second row sees coordinate 1 (learned) and 2 (new)
    assert math.isclose(loss[1], -math.log(1 - p2))
    assert w[0] > 0 and w[2] < 0 and w[3] == 0
    w_l1, _ = space["ftrl"](rows, y, 10.0, alpha=0.5, beta=1.0, l2=0.0, bits=2)
    assert (w_l1 == 0).all()  # no sum of gradients reaches lambda1
    assert space["weights"](np.array([0.9, -2.0]), np.zeros(2), 1.0, 1.0, 1.0, 0.0)[0] == 0


def test_single_slot_auctions():
    space = functions("s07_first_price", {"second_price", "first_price"}, {"np": np})
    rivals = np.array([[0.3, 0.6], [0.9, 0.1]])
    assert space["second_price"](0.8, 0.8, rivals).tolist() == [0.8 - 0.6, 0.0]
    assert np.allclose(space["first_price"](0.8, 0.7, rivals), [0.1, 0.0])
    assert space["first_price"](0.8, 0.8, rivals).tolist() == [0.0, 0.0]


def gsp_space():
    return functions("s08_gsp", {"gsp", "outcome"}, {"np": np, "SLOTS": 3})


def test_gsp_by_hand():
    gsp = gsp_space()["gsp"]
    bid = np.array([[2.0, 1.0, 3.0, 0.5]])
    q = np.array([[0.1, 0.4, 0.05, 0.2]])  # scores 0.2, 0.4, 0.15, 0.1
    win, price = gsp(bid, q)
    assert win.tolist() == [[1, 0, 2]]
    assert np.allclose(price, [[0.2 / 0.4, 0.15 / 0.1, 0.1 / 0.05]])
    win, price = gsp(bid, q, reserve=1.5)  # bidders 1 and 3 excluded
    assert win.tolist() == [[0, 2, -1]] and np.allclose(price, [[1.5, 1.5, 0.0]])
    w2, p2 = gsp(bid, 7 * q)
    assert (w2 == gsp(bid, q)[0]).all() and np.allclose(p2, gsp(bid, q)[1])
    w1, p1 = gsp(bid, q, slots=1)
    assert w1.tolist() == [[1]] and np.allclose(p1, [[0.5]])


def test_outcome_by_hand():
    space = gsp_space()
    space.update(THETA=np.array([1.0, 0.5, 1 / 3]), q_true=np.array([[0.1, 0.2, 0.3, 0.4]]),
                 value=np.array([[1.0, 2.0, 3.0, 4.0]]))
    clicks, revenue, surplus = space["outcome"](np.array([[3, 1, -1]]),
                                                np.array([[2.0, 1.0, 0.0]]))
    assert np.isclose(clicks[0], 0.4 + 0.5 * 0.2)
    assert np.isclose(revenue[0], 0.4 * 2.0 + 0.1 * 1.0)
    assert np.isclose(surplus[0], 0.4 * (4 - 2) + 0.1 * (2 - 1))
