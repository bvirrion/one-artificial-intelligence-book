"""A recommender for MovieLens, end to end: the acceptance test first (chapter 21)."""
import lightgbm as lgb
import numpy as np
from lab.evalstats import paired_bootstrap
from lab.rankmetrics import bootstrap, hits, ndcg_at_k, reciprocal_rank
from movies import (
    HELD,
    fitted,
    genres,
    half_step,
    histories,
    matrix,
    ratings,
    split,
    top_k,
    tower_model,
    tower_scores,
)

r = ratings()  # MovieLens ml-latest-small, cached locally
train, valid, test = split(r)
n_users, n_items = r.user.nunique(), r.item.nunique()
seen = histories(r[~r.index.isin(test.index)], n_users)  # train and validation
held = histories(test, n_users)  # each user's last five ratings


def recall(top, k=10):
    """Per user: the share of their five held-out movies among the top k."""
    return np.array([np.isin(h, t).mean()
                     for h, t in zip(held, top[:, :k], strict=True)])


def accept(name, system, baseline):
    """PASS when the system beats the baseline by more than the noise: the 95 % paired
    bootstrap interval of the mean difference lies above zero."""
    iv = paired_bootstrap(system, baseline, seed=0)
    verdict = "PASS" if iv.low > 0 else "FAIL"
    print(f"{name}: gain {iv.estimate:+.4f} [{iv.low:+.4f}, {iv.high:+.4f}] {verdict}")
    return iv.low > 0


popularity = np.bincount(train.item, minlength=n_items).astype(float)
genre = genres(r)[0]
before = r[~r.index.isin(test.index)]  # train and validation: the history at test time
YEAR = 365 * 86_400


def stage(kind, frame):
    """Every user's candidates (ALS and towers, 200 each) and their features, from the
    models fitted on `kind` and the history in `frame`."""
    m = fitted(kind)  # ALS and two towers, trained once and cached
    hist = histories(frame, n_users)
    R = matrix(frame, n_users, n_items)
    als = half_step(m["Y"], R * 10.0, 20.0) @ m["Y"].T  # users folded in from frame
    tower = tower_scores(tower_model(m["towers"], n_items, genre), hist, n_items)
    a, b = top_k(tower, hist, 200), top_k(als, hist, 200)
    taste = (R @ genre) / np.maximum(R.sum(axis=1), 1)  # each user's genre shares
    key = np.sort(frame.item.to_numpy() * 2**31 + frame.ts.to_numpy())
    now = frame.groupby("user").ts.max().to_numpy()  # each user's last rating
    out = []
    for u in range(n_users):
        c = np.union1d(a[u], b[u])
        recent = (np.searchsorted(key, c * 2**31 + now[u], "right")
                  - np.searchsorted(key, c * 2**31 + now[u] - YEAR))  # the last year
        out.append((c, np.c_[tower[u, c], als[u, c], np.log1p(popularity[c]),
                             np.log1p(recent), genre[c] @ np.asarray(taste)[u],
                             np.full(len(c), np.log(len(hist[u])))]))
    return out


LGB = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15,
       "min_data_in_leaf": 50, "num_threads": 1, "deterministic": True, "seed": 0,
       "verbose": -1}


def ranker(kind):
    """LambdaMART on the validation ratings, over candidates from history `train`."""
    rows = stage(kind, train)
    labels = [np.isin(c, h) for (c, _), h in zip(rows, histories(valid, n_users),
                                                  strict=True)]
    data = lgb.Dataset(np.vstack([f for _, f in rows]), np.concatenate(labels),
                       group=[len(c) for c, _ in rows])
    found = np.mean([lab.sum() / HELD for lab in labels])
    return lgb.train(LGB, data, num_boost_round=200), found


serve = stage("train", before)  # the test's candidates: history train and validation


def ranked(score):
    """Each user's top 10 candidates by score(features)."""
    return np.array([c[np.argsort(-score(f), kind="stable")[:10]] for c, f in serve])


model, _ = ranker("train")
tops = {"popularity": top_k(np.tile(popularity, (n_users, 1)), seen, 10),
        "ALS": ranked(lambda f: f[:, 1]), "two towers": ranked(lambda f: f[:, 0]),
        "system": ranked(model.predict)}
metrics = {}
print("offline, 610 test users    recall at 10            nDCG at 10              MRR")
for name, top in tops.items():
    gains = hits(top, held)
    metrics[name] = (recall(top), ndcg_at_k(gains, 10, ideal=np.ones((n_users, HELD))),
                     reciprocal_rank(top, held))
    cells = ["{:.4f} [{:.4f}, {:.4f}]".format(*bootstrap(m)) for m in metrics[name]]
    print(f"  {name:12s} " + "  ".join(cells))
for other in ("popularity", "ALS"):
    accept(f"offline, system against {other} (recall at 10)",
           metrics["system"][0], metrics[other][0])
