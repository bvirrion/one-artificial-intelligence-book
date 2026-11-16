"""Chart data for chapter 14: item popularity by rank (s01's log), recall at k for
popularity, svd and als on the two splits (s08), and a cold user's recall against the
views seen (s10)."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

import numpy as np
from lab.rankmetrics import hits
from scipy.sparse.linalg import svds

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    S = runpy.run_path(str(HERE / "steps" / "s08_random_split.py"))
world, log = S["world"], S["log"]
count = np.sort(np.bincount(log.item, minlength=world.n_items))[::-1]
with (OUT / "popularity.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["rank", "views"])
    out.writerows([r + 1, int(v)] for r, v in enumerate(count) if v > 0)
curves = {}
for split_name, split in (("last", S["leave_last_out"]), ("random", S["random_holdout"])):
    train, test = split(log)
    R = S["matrix"](train)
    users, held = test.user.to_numpy(), test.item.to_numpy()
    u, s, vt = svds((R > 0).astype(float), k=16)
    X, Y = S["als"](R)
    scores = {"pop": np.tile(np.asarray(R.sum(axis=0)).ravel(), (len(users), 1)),
              "svd": (u[users] * s) @ vt, "als": X[users] @ Y.T}
    for name, sc in scores.items():
        h = hits(S["top_k"](sc, users, R, k=50), held)
        curves[f"{split_name}_{name}"] = np.cumsum(h, axis=1).clip(0, 1).mean(axis=0)
with (OUT / "recall_k.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["k", *curves])
    out.writerows([k + 1, *(f"{c[k]:.4f}" for c in curves.values())] for k in range(50))
with contextlib.redirect_stdout(io.StringIO()):
    C = runpy.run_path(str(HERE / "steps" / "s10_cold_user.py"))
with (OUT / "cold.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["views", "pop", "als"])
    for n in range(11):
        found = {"pop": 0, "als": 0}
        for user in C["cold"]:
            seen = C["history"][user][:n]
            als_score = C["Yw"] @ C["fold_in"](seen, C["Yw"]) if n else C["pop_warm"]
            for name, score in (("pop", C["pop_warm"]), ("als", als_score)):
                sc = score.astype(float).copy()
                sc[seen] = -np.inf
                found[name] += C["target"][user] in np.argsort(-sc, kind="stable")[:20]
        out.writerow([n, f"{found['pop'] / len(C['cold']):.4f}", f"{found['als'] / len(C['cold']):.4f}"])
