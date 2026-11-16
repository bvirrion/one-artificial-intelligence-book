"""Learning to rank on the generated shop's catalogue (chapter 16)."""
import numpy as np
import scipy.sparse as sp
from lab.rankmetrics import ndcg_at_k
from lab.recsim import CATEGORIES, CLICK_A, CLICK_B, examination, make_recsim
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log(days=90)  # the history before the requests
K, PAGE = 30, 10  # candidates per request, items on a page

R = sp.csr_matrix((np.ones(len(log)), (log.user, log.item)), shape=(world.n_users, world.n_items))
U, S, VT = svds((R > 0).astype(float), k=16)  # chapter 14's factorisation: the candidate generator
popularity = np.log1p(np.asarray(R.sum(axis=0)).ravel())
activity = np.log1p(np.asarray(R.sum(axis=1)).ravel())
shares = np.zeros((world.n_users, len(CATEGORIES)))  # each user's views by category, as shares
np.add.at(shares, (log.user.to_numpy(), world.category[log.item.to_numpy()]), 1)
shares /= np.maximum(shares.sum(axis=1, keepdims=True), 1)
NAMES = ["svd score", "popularity", "category share", "log price", "age", "activity"]


def requests(n, seed):
    """n requests: users drawn in proportion to their activity, on days 90 to 119."""
    rng = np.random.default_rng(seed)
    return rng.choice(world.n_users, n, p=world.activity / world.activity.sum()), rng.integers(90, 120, n)


def candidates(users, days):
    """Each request's K best unseen items by the factorisation, best first, and their features."""
    score = (U[users] * S) @ VT
    score[R[users].toarray() > 0] = -np.inf
    cand = np.argsort(-score, axis=1, kind="stable")[:, :K]
    x = np.stack([np.take_along_axis(score, cand, axis=1), popularity[cand],
                  shares[users[:, None], world.category[cand]], np.log(world.price[cand]),
                  np.clip(days[:, None] - world.launch[cand], 0, None) / world.days,
                  np.repeat(activity[users][:, None], K, axis=1)], axis=-1)
    return cand, x


users, days = requests(20_000, seed=1)
cand, x = candidates(users, days)
logged = world.show(users, cand[:, :PAGE], day=days, seed=2)  # today's ranker: the factorisation's order
click = logged["click"]
test_users, test_days = requests(5_000, seed=3)
test_cand, test_x = candidates(test_users, test_days)
gain = world.utility(test_users, test_cand, test_days)  # the simulator's truth, never shown to a model


def flat(a):
    """(pages, items, features) as rows of features."""
    return a.reshape(-1, a.shape[-1])


def scored(model):
    """The model's score of every test candidate, one row per request."""
    return model.decision_function(flat(test_x)).reshape(test_cand.shape)


def top_utility(score):
    """The mean true utility of the 10 candidates a score puts first."""
    order = np.argsort(-score, axis=1, kind="stable")[:, :PAGE]
    return np.take_along_axis(gain, order, axis=1).mean()


def dcg(gains, k=PAGE):
    """Discounted cumulative gain: the gains in rank order, each over log2(rank + 1)."""
    g = gains[:, :k]
    return (g / np.log2(np.arange(2, g.shape[1] + 2))).sum(axis=1)


def ndcg(score):
    """Mean nDCG at 10 of ordering each test request's candidates by score, with the true
    utility as the gain: 1 for the best possible order."""
    ranked = np.take_along_axis(gain, np.argsort(-score, axis=1, kind="stable"), axis=1)
    return (dcg(ranked) / dcg(-np.sort(-gain, axis=1))).mean()


TODAY = -np.arange(K)[None, :].repeat(len(test_users), 0)  # today's ranker: the candidates' order
assert np.isclose(ndcg(TODAY), ndcg_at_k(gain, PAGE).mean())  # the same as lab.rankmetrics
pointwise = LogisticRegression(max_iter=1_000).fit(flat(x[:, :PAGE]), click.ravel())

order = np.argsort(np.random.default_rng(6).random((len(users), PAGE)), axis=1)  # a random order per page
shuffled = np.take_along_axis(cand[:, :PAGE], order, axis=1)
x_shuffled = np.take_along_axis(x[:, :PAGE], order[..., None], axis=1)
randomised = world.show(users, shuffled, day=days, seed=7)  # the same pages, shown in random order
appeal = 1 / (1 + np.exp(-(CLICK_A + CLICK_B * world.affinity(users, shuffled, days))))
truth = examination(np.arange(PAGE)) * appeal.mean()  # the simulator's examination times the mean appeal


def swap_experiment(n=20_000, seed=8):
    """On n more requests, swap the item at position 1 with the one at a position k drawn
    uniformly from 1 to 10; the click rate of the former first item at k, over its click
    rate when left at 1, estimates the examination at k relative to position 1."""
    rng = np.random.default_rng(seed)
    u, d = requests(n, seed)
    c, _ = candidates(u, d)
    page, k, rows = c[:, :PAGE].copy(), rng.integers(0, PAGE, n), np.arange(n)
    page[rows, 0], page[rows, k] = page[rows, k], page[rows, 0]
    clicked = world.show(u, page, day=d, seed=seed)["click"][rows, k]
    rate = np.array([clicked[k == j].mean() for j in range(PAGE)])
    return rate / rate[0], np.bincount(k, minlength=PAGE)


propensity, _ = swap_experiment()


def ipw(clip=None):
    """A pointwise click model on the logged pages, each click weighted by one over the
    estimated examination of its position, the weights capped at `clip`."""
    weight = 1 / propensity if clip is None else np.minimum(1 / propensity, clip)
    w = np.where(click, weight[None, :], 1.0)
    return LogisticRegression(max_iter=1_000).fit(flat(x[:, :PAGE]), click.ravel(), sample_weight=w.ravel())


weight = np.where(logged["purchase"], 1 / propensity[None, :], 1.0)
buy = LogisticRegression(max_iter=1_000).fit(flat(x[:, :PAGE]), logged["purchase"].ravel(),
                                             sample_weight=weight.ravel())
shown, bought = cand[:, :PAGE].ravel(), logged["purchase"].ravel()
sold = np.bincount(shown[bought], minlength=world.n_items)
back = np.bincount(shown[bought & logged["returned"].ravel()], minlength=world.n_items)
prior = back.sum() / sold.sum()
returns = (back + 5 * prior) / (sold + 5)  # each item's return rate, shrunk towards the mean
click_score = scored(ipw())
p_buy = 1 / (1 + np.exp(-scored(buy)))
print(f"logged: {sold.sum():,} purchases, {back.sum():,} returned ({prior:.1%})")
print("page ranked by                 clicks  purchases  returns  per 100 pages; returns per purchase")
pages = [("clicks only", click_score)] + [(f"purchases, return weight {w}", np.log(p_buy) - w * returns[test_cand])
                                         for w in (0, 2, 5, 10, 20)]
for name, score in pages:
    top = np.take_along_axis(test_cand, np.argsort(-score, axis=1, kind="stable")[:, :PAGE], axis=1)
    out = world.show(test_users, top, day=test_days, seed=12)
    c, b, r = (100 * out[key].sum(axis=1).mean() for key in ("click", "purchase", "returned"))
    print(f"  {name:28s} {c:6.1f} {b:10.1f} {r:8.1f} {r / b:20.1%}")
