"""The weekend problem: popularity against ALS as the skew of popularity grows. Each run
is the chapter's s07 with another exponent of the power law."""
import contextlib
import io
from pathlib import Path

import numpy as np

_SRC = (Path(__file__).resolve().parents[1] / "steps" / "s07_als.py").read_text(encoding="utf8")
_SRC = _SRC[:_SRC.index("X, Y = als(R, verbose=True)")]

print("skew  top 20 share  held out in top 20  popularity     als   utility: pop     als")
for alpha in (0.6, 0.8, 1.0, 1.2):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(_SRC.replace("make_recsim(seed=0)", f"make_recsim(seed=0, alpha={alpha})"), ns)
    world, R, users, held, pop = ns["world"], ns["R"], ns["users"], ns["held"], ns["popularity"]
    order = np.argsort(-pop, kind="stable")
    X, Y = ns["als"](R)
    rank_pop = ns["top_k"](np.tile(pop, (len(users), 1)), users, R)
    rank_als = ns["top_k"](X[users] @ Y.T, users, R)
    r_pop = (rank_pop == held[:, None]).any(axis=1).mean()
    r_als = (rank_als == held[:, None]).any(axis=1).mean()
    print(f"  {alpha:3.1f} {pop[order[:20]].sum() / pop.sum():12.1%} {np.isin(held, order[:20]).mean():19.1%} "
          f"{r_pop:11.4f} {r_als:7.4f} {world.utility(users, rank_pop).mean():15.4f} "
          f"{world.utility(users, rank_als).mean():7.4f}")
