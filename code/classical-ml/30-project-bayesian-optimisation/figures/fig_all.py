"""Figure data for chapter 30: best-so-far against tries for both searches; the surrogate and expected improvement
on a slice through the learning rate at three stages of one run; the order of one run's tries on two knobs."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_objective import objective, settings  # noqa: E402
from s03_surrogate import Surrogate  # noqa: E402
from s04_ei import expected_improvement  # noqa: E402
from s05_loop import bayes_opt  # noqa: E402
from s06_compare import curves  # noqa: E402


def save(name, rows, header, fmt="%.5f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


rs, bo = curves()
k = np.arange(1, 41)
save("best.csv", np.c_[k, rs.mean(0), rs.std(0), bo.mean(0), bo.std(0)], "k,rs,rs_sd,bo,bo_sd")

U, v = bayes_opt(0)
anchor = U[v.argmax()]
grid = np.linspace(0, 1, 101)
S = np.tile(anchor, (101, 1))
S[:, 0] = grid
lr = np.log10([settings(s)["learning_rate"] for s in S])
truth = np.array([objective(s) for s in S[::4]])
save("slice_truth.csv", np.c_[lr[::4], truth], "lr,auc")
for n in (8, 16, 32):
    gp = Surrogate(U[:n], v[:n])
    m, s = gp.predict(S)
    ei = expected_improvement(m, s, v[:n].max())
    save(f"slice_{n}.csv", np.c_[lr, m, m - 2 * s, m + 2 * s, ei / ei.max()], "lr,mean,lo,hi,ei")
    near = np.abs(U[:n, 1:] - anchor[1:]).max(1) < 0.15  # tries close to the slice on the other three knobs
    pts = np.c_[np.log10([settings(u)["learning_rate"] for u in U[:n][near]]), v[:n][near]]
    if len(pts):  # none lie near the line after 8 tries
        save(f"slice_pts_{n}.csv", pts, "lr,auc")

knobs = [settings(u) for u in U]
save("order_bo.csv", np.c_[np.arange(1, 41), [np.log10(s["learning_rate"]) for s in knobs],
                           [np.log10(s["min_child_weight"]) for s in knobs], v], "order,lr,mcw,auc")
Ur = np.random.default_rng(0).random((40, 4))
knobs = [settings(u) for u in Ur]
save("order_rs.csv", np.c_[[np.log10(s["learning_rate"]) for s in knobs],
                           [np.log10(s["min_child_weight"]) for s in knobs]], "lr,mcw")
