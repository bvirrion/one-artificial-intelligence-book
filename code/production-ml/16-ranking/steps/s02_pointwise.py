"""Learning to rank on the generated shop's catalogue (chapter 16)."""
import numpy as np
import scipy.sparse as sp
from lab.recsim import CATEGORIES, make_recsim
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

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


pointwise = LogisticRegression(max_iter=1_000).fit(flat(x[:, :PAGE]), click.ravel())
test_logged = world.show(test_users, test_cand[:, :PAGE], day=test_days, seed=4)
auc = roc_auc_score(test_logged["click"].ravel(), scored(pointwise)[:, :PAGE].ravel())
print(f"pointwise click model: AUC {auc:.3f} on the test requests' logged clicks")
print("mean true utility of the first 10:")
for name, score in (("today's ranker", -np.arange(K)[None, :].repeat(len(test_users), 0)),
                    ("pointwise", scored(pointwise)), ("the truth", gain)):
    print(f"  {name:15s} {top_utility(score):.4f}")
