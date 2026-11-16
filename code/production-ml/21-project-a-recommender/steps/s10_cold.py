"""A recommender for MovieLens, end to end: the acceptance test first (chapter 21)."""
import lightgbm as lgb
import numpy as np
from lab.evalstats import paired_bootstrap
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
    last = frame.groupby("user").ts.max()  # each user's last rating, if any
    now = last.reindex(range(n_users), fill_value=0).to_numpy()
    out = []
    for u in range(n_users):
        c = np.union1d(a[u], b[u])
        recent = (np.searchsorted(key, c * 2**31 + now[u], "right")
                  - np.searchsorted(key, c * 2**31 + now[u] - YEAR))  # the last year
        out.append((c, np.c_[tower[u, c], als[u, c], np.log1p(popularity[c]),
                             np.log1p(recent), genre[c] @ np.asarray(taste)[u],
                             np.full(len(c), np.log(max(len(hist[u]), 1)))]))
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
new = np.random.default_rng(1).choice(n_users, 100, replace=False)
arrived = before[~before.user.isin(new)]  # 100 users arrive with no rating yet
rows = stage("train", arrived)
cold = histories(arrived, n_users)
system = np.array([c[np.argsort(-model.predict(f), kind="stable")[:10]]
                   for c, f in rows])
fallback = system.copy()
fallback[new] = top_k(np.tile(popularity, (len(new), 1)), cold[new], 10)
for name, top in (("no fallback", system), ("popularity fallback", fallback)):
    hit = recall(top) * HELD
    print(f"{name}: new users, {hit[new].sum():.0f} of {HELD * len(new)} test "
          f"movies in the top 10;\n  the others, recall at 10 "
          f"{np.delete(recall(top), new).mean():.4f}")
top = ranked(model.predict)  # the 610 users with their histories again
pop10 = top_k(np.tile(popularity, (n_users, 1)), seen, 10)
pairs = list(zip(test.user, test.item, strict=True))
found = np.array([i in top[u] for u, i in pairs])
found_pop = np.array([i in pop10[u] for u, i in pairs])
count = popularity[test.item.to_numpy()]  # each test movie's training ratings
head = int(np.quantile(popularity[popularity > 0], 0.9))
for name, part in (("new: no training rating", count == 0),
                   (f"tail: 1 to {head - 1} ratings", (count > 0) & (count < head)),
                   (f"head: {head} or more", count >= head)):
    print(f"test movies {name}: {part.mean():.3f} of the test;\n  found by the "
          f"system {found[part].mean():.4f}, by popularity "
          f"{found_pop[part].mean():.4f}")
