"""Interleaving against an A/B test when customers differ in how much they click: the 40,000
interleaved sessions of steps/s12_interleave.py, with each customer's clicks thinned."""
from pathlib import Path

import numpy as np

SRC = (Path(__file__).resolve().parents[1] / "steps" / "s12_interleave.py").read_text(encoding="utf8")
exec(compile(SRC[:SRC.index("print(f\"{N:,} sessions")], "s12_interleave.py", "exec"), globals())
teams = np.array(teams)  # noqa: F821 (defined by the exec)
arm_a = world.show(on_users, rank_a[:, :PAGE], day=on_days, seed=15)["click"]  # noqa: F821
arm_b = world.show(on_users, rank_b[:, :PAGE], day=on_days, seed=16)["click"]  # noqa: F821
print(f"{N:,} requests; each customer keeps a click at a rate: 1 as in the chapter, else of mean 0.5")  # noqa: F821
print("customers' rates        interleaved sessions   A/B sessions, both arms   ratio")
for name, beta in (("all 1", 1.0), ("all 0.5", None), ("Beta(4, 4)", 4.0), ("Beta(0.5, 0.5)", 0.5)):
    keep_p = 0.5 if beta is None else 1.0 if beta == 1.0 else np.random.default_rng(17).beta(beta, beta, N)[:, None]  # noqa: F821
    thin = np.random.default_rng(18).random(clicked.shape) < keep_p  # noqa: F821 (a click survives at the rate)
    c = clicked & thin  # noqa: F821
    n_inter = sessions_needed(np.sign((c & (teams == 0)).sum(1) - (c & (teams == 1)).sum(1)))  # noqa: F821
    xa, xb = (arm_a & thin).sum(1), (arm_b & thin).sum(1)
    n_ab = 2 * (1.96 + 0.84) ** 2 * (xa.var() + xb.var()) / (xa.mean() - xb.mean()) ** 2
    print(f"{name:22s} {n_inter:20,.0f} {n_ab:25,.0f} {n_ab / n_inter:7.2f}")
