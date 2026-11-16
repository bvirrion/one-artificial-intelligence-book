"""Chapter 20's shop: a recommender retrained every night on the clicks it caused.

loop(eps, sigma) -> dict of arrays, sixty nights of lab.recsim's shop from day 60, run
once and cached: each night 2,000 users see a slate of ten items from chapter 14's
implicit ALS, retrained on the organic log of days 0-59 plus every click the slates
caused. eps > 0 replaces each slot, with chance eps, by an item drawn uniformly from
the catalogue; sigma > 0 ranks by item factors drawn from their posterior (Thompson
sampling). model(days, f, reg) -> (X, Y): ALS on the organic log alone.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from lab.recsim import examination, make_recsim
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint

world = make_recsim(seed=0)  # 5,000 users, 2,000 items, 120 days
N_USERS, N_ITEMS = world.n_users, world.n_items
SLOTS, FACTORS, REG, ALPHA = 10, 16, 5.0, 10.0
START, NIGHTS, PER_NIGHT, PANEL = 60, 60, 2_000, 500
THETA = examination(np.arange(SLOTS))  # chapter 16's examination by position


def half_step(Y, C, reg):
    """Chapter 14's half step, every row solved at once: a ridge regression on Y of
    preference 1 for each viewed item, weight 1 + C, and 0 for the rest."""
    f, coo = Y.shape[1], C.tocoo()
    A = np.broadcast_to(Y.T @ Y + reg * np.eye(f), (C.shape[0], f, f)).copy()
    Yc = Y[coo.col]
    np.add.at(A, coo.row, coo.data[:, None, None] * Yc[:, :, None] * Yc[:, None, :])
    b = np.zeros((C.shape[0], f))
    np.add.at(b, coo.row, (1 + coo.data)[:, None] * Yc)
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def als(R, X, Y, iters, reg=REG):
    C = R.tocsr().astype(float)
    C.data = ALPHA * C.data
    Ct = C.T.tocsr()
    for _ in range(iters):
        X = half_step(Y, C, reg)
        Y = half_step(X, Ct, reg)
    return X, Y


def matrix(users, items):
    return sp.csr_matrix((np.ones(len(users)), (users, items)),
                         shape=(N_USERS, N_ITEMS))


def model(days=START, f=FACTORS, reg=REG, iters=10):
    """ALS on the organic log of days [0, days), from a seeded start."""
    log = world.log(days=days)
    rng = np.random.default_rng(0)
    X, Y = rng.normal(0, 0.01, (N_USERS, f)), rng.normal(0, 0.01, (N_ITEMS, f))
    return als(matrix(log.user, log.item), X, Y, iters, reg)


def best_value(users, day, bought):
    """The examination-weighted utility of each user's best possible slate."""
    u = world.utility(users, np.arange(N_ITEMS), day)
    u[:, world.launch > day] = 0.0
    u[bought[users]] = 0.0
    return (np.sort(u, axis=1)[:, ::-1][:, :SLOTS] * THETA).sum(axis=1)


def _run(name):
    spec = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    eps, sigma = spec["eps"], spec["sigma"]
    rng = np.random.default_rng([spec["seed"], 20])
    organic = world.log(days=START)
    rows, cols = list(organic.user), list(organic.item)
    X, Y = model()
    bought = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    shown_to = np.zeros((N_ITEMS, FACTORS, FACTORS))  # exposure: sum of theta x x'
    p = world.activity / world.activity.sum()
    out = {k: [] for k in ("users", "slates", "click", "purchase", "value", "best")}
    for night in range(NIGHTS):
        day = START + night
        users = rng.choice(N_USERS, PER_NIGHT, replace=False, p=p)
        Ys = Y
        if sigma:  # one draw of every item's factors from its posterior
            L = np.linalg.cholesky(shown_to + REG * np.eye(FACTORS))
            z = rng.normal(size=(N_ITEMS, FACTORS, 1))
            Ys = Y + sigma * np.linalg.solve(np.transpose(L, (0, 2, 1)), z)[:, :, 0]
        s = X[users] @ Ys.T
        s[:, world.launch > day] = -np.inf
        s[bought[users]] = -np.inf
        slates = np.argsort(-s, axis=1, kind="stable")[:, :SLOTS]
        if eps:
            live = np.flatnonzero(world.launch <= day)
            swap = rng.random(slates.shape) < eps
            slates = np.where(swap, rng.choice(live, slates.shape), slates)
        xs = X[users][:, None, :] * np.ones((1, SLOTS, 1))
        np.add.at(shown_to, slates.ravel(),
                  (THETA[None, :, None, None] * xs[..., :, None] * xs[..., None, :])
                  .reshape(-1, FACTORS, FACTORS))
        res = world.show(users, slates, day=day, seed=1_000 + night)
        value = (world.utility(users[:PANEL], slates[:PANEL], day) * THETA).sum(axis=1)
        out["best"].append(best_value(users[:PANEL], day, bought))
        b_u, b_k = np.nonzero(res["purchase"])
        bought[users[b_u], slates[b_u, b_k]] = True
        c_u, c_k = np.nonzero(res["click"])
        rows += list(users[c_u])
        cols += list(slates[c_u, c_k])
        if night == NIGHTS - 1:
            out["X"], out["Y"] = X, Y  # the model that chose the last night's slates
        X, Y = als(matrix(rows, cols), X, Y, 2)  # warm start, two sweeps a night
        for k, v in (("users", users), ("slates", slates), ("click", res["click"]),
                     ("purchase", res["purchase"]), ("value", value)):
            out[k].append(v)
    path = cache_dir() / f"{name}.npz"
    tmp = path.with_name(f"{name}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in out.items()})
    os.replace(tmp, path)
    atomic_json(spec, cache_dir() / f"{name}.json")


def loop(eps=0.0, sigma=0.0, seed=0):
    """Sixty nights of the loop, cached: arrays indexed by night."""
    spec = {"eps": eps, "sigma": sigma, "seed": seed}
    code = Path(__file__).read_text(encoding="utf8")
    name = "pml-loop-" + fingerprint(json.dumps(spec, sort_keys=True), code)
    if not (cache_dir() / f"{name}.npz").exists():
        atomic_json(spec, cache_dir() / f"{name}.spec.json")
    here = str(Path(__file__).resolve())
    cached_run(name, [sys.executable, here, "--loop", name], outputs=(".npz", ".json"))
    with np.load(cache_dir() / f"{name}.npz") as saved:
        return dict(saved)


if __name__ == "__main__" and sys.argv[1:2] == ["--loop"]:
    _run(sys.argv[2])
