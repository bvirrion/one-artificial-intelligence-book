"""Learning to rank on the generated shop's catalogue (chapter 16)."""
import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.rankmetrics import ndcg_at_k
from lab.recsim import CATEGORIES, make_recsim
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

mean, std = flat(x).mean(axis=0), flat(x).std(axis=0)


def pairwise(epochs=300, seed=0):
    """RankNet: a small network scored on pairs of the same page, a clicked item against an
    unclicked one, with the loss log(1 + exp(-(s_i - s_j)))."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(len(NAMES), 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    feats = torch.tensor((x[:, :PAGE] - mean) / std, dtype=torch.float32)
    clicked = torch.tensor(click)
    pairs = clicked[:, :, None] & ~clicked[:, None, :]  # i clicked, j not, on the same page
    for _ in range(epochs):
        s = net(feats).squeeze(-1)
        loss = F.softplus(-(s[:, :, None] - s[:, None, :]))[pairs].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(torch.tensor((test_x - mean) / std, dtype=torch.float32)).squeeze(-1).numpy()


LGB = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
       "num_threads": 1, "deterministic": True, "seed": 0, "verbose": -1}


def lambdamart(rows=300):
    """LightGBM's lambdarank: boosted trees on the logged pages, clicks as labels, one group per page."""
    data = lgb.Dataset(flat(x[:, :PAGE]), click.ravel().astype(int), group=np.full(len(users), PAGE))
    model = lgb.train(LGB, data, num_boost_round=rows)
    return model.predict(flat(test_x)).reshape(test_cand.shape)


for name, score in (("today's ranker", TODAY), ("pointwise", scored(pointwise)), ("pairwise", pairwise()),
                    ("LambdaMART", lambdamart()), ("the truth", gain)):
    print(f"  {name:15s} nDCG at 10 {ndcg(score):.4f}")
