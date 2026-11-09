"""Figure data for chapter 25: contours of three answers, traces, mean-field against truth, cost against error."""
import sys
from pathlib import Path

import contourpy
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s02_laplace import W0, W1, grid_truth, laplace, make_data  # noqa: E402
from s03_metropolis import metropolis  # noqa: E402
from s08_vi import fit_vi  # noqa: E402

MASSES = (0.5, 0.9)
CHI2 = {0.5: -2 * np.log(0.5), 0.9: -2 * np.log(0.1)}  # 2-D Gaussian: mass within radius r is 1 - e^(-r^2/2)


def save(name, rows, header, fmt="%.4f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


def with_breaks(lines):
    """Join polylines into one table, a row of nan between them, for unbounded coords=jump."""
    rows = []
    for line in lines:
        rows.extend(line.tolist())
        rows.append([np.nan, np.nan])
    return np.array(rows)


def ellipse(mean, cov, r2, n=121):
    t = np.linspace(0, 2 * np.pi, n)
    return mean + np.sqrt(r2) * np.column_stack([np.cos(t), np.sin(t)]) @ np.linalg.cholesky(cov).T


def grid_contour(p, mass):
    """The density level whose region above holds the given mass: the highest-density region's edge."""
    flat = np.sort(p.ravel())[::-1]
    level = flat[np.searchsorted(np.cumsum(flat), mass)]
    return contourpy.contour_generator(W0, W1, p).lines(level)


x, y = make_data()
for shift in (0, 1):
    p, mean, cov, _ = grid_truth(x + shift, y)
    w, cov_l, _, _ = laplace(x + shift, y)
    m, s, _, _ = fit_vi(x + shift, y)
    for mass in MASSES:
        tag = f"{shift}_{int(mass * 100)}"
        save(f"grid_{tag}.csv", with_breaks(grid_contour(p, mass)), "w0,w1")
        save(f"laplace_{tag}.csv", ellipse(w, cov_l, CHI2[mass]), "w0,w1")
        save(f"vi_{tag}.csv", ellipse(m, np.diag(s**2), CHI2[mass]), "w0,w1")
    chain = metropolis(x + shift, y, step=1.0)[0][1000:]
    save(f"chain_{shift}.csv", chain[::60], "w0,w1")  # every 60th state: about 317 points

for step, name in ((0.02, "small"), (1.0, "good"), (30.0, "large")):
    chain = metropolis(x, y, step=step, n=2000)[0]
    save(f"trace_{name}.csv", np.column_stack([np.arange(1, 2001), chain[:, 1]]), "t,slope")

for rho in (0.5, 0.9, 0.99):
    cov = np.array([[1.0, rho], [rho, 1.0]])
    save(f"truth_{round(rho * 100)}.csv", ellipse(np.zeros(2), cov, 4.0), "z1,z2")  # two standard deviations
    save(f"meanfield_{round(rho * 100)}.csv", ellipse(np.zeros(2), np.eye(2) * (1 - rho**2), 4.0), "z1,z2")

_, mean, cov, _ = grid_truth(x, y)
sd = np.sqrt(np.diag(cov))
rows = []
for n in (1000, 3000, 10000, 30000, 100000):
    errs = []
    for seed in range(10):  # the seeds of the weekend problem
        chain = metropolis(x, y, step=1.0, n=n, seed=seed)[0][n // 10:]
        errs.append((np.abs(chain.mean(0) - mean).max(), np.abs(chain.std(0) - sd).max()))
    rows.append((n, *np.mean(errs, axis=0)))
save("cost_chain.csv", np.array(rows), "evals,mean_err,sd_err")
w, cov_l, _, _ = laplace(x, y)
m, s, _, nfev = fit_vi(x, y)
save("cost_laplace.csv", np.array([[20, np.abs(w - mean).max(), np.abs(np.sqrt(np.diag(cov_l)) - sd).max()]]),
     "evals,mean_err,sd_err")
save("cost_vi.csv", np.array([[nfev * 40, np.abs(m - mean).max(), np.abs(s - sd).max()]]), "evals,mean_err,sd_err")
print(np.round(np.array(rows), 4))
