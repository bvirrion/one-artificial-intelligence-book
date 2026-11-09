"""Figure data for chapter 24: prior and posterior lines, the predictive band, coverage against x, the evidence."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s05_predictive import NOISE, PRIOR_SD, features, make_data, posterior, predictive  # noqa: E402
from s06_coverage import Z90, coverage  # noqa: E402
from s10_evidence import GRID, surface  # noqa: E402

XS = np.linspace(0, 12, 49)


def save(name, rows, header, fmt="%.4f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


def lines():
    x, y = make_data()
    mean, cov = posterior(features(x), y)
    rng = np.random.default_rng(4)
    for name, W in (("prior", rng.normal(0, PRIOR_SD, (20, 2))), ("posterior", rng.multivariate_normal(mean, cov, 20))):
        save(f"lines_{name}.csv", np.column_stack([XS, features(XS) @ W.T]),
             "x," + ",".join(f"l{i}" for i in range(20)))
    save("data.csv", np.column_stack([x, y]), "x,y")


def band():
    x, y = make_data()
    mean, cov = posterior(features(x), y)
    mu, var, _ = predictive(XS, mean, cov)
    save("band.csv", np.column_stack([XS, mu, mu - Z90 * NOISE, mu + Z90 * NOISE, mu - Z90 * np.sqrt(var),
                                      mu + Z90 * np.sqrt(var)]), "x,mean,lo_noise,hi_noise,lo_all,hi_all")


def cover():
    at = np.arange(0, 13, 1.0)
    save("coverage.csv", np.column_stack([at, coverage(at), coverage(at, weights=False)]), "x,both,noise")


def evidence():
    x, y = make_data(50)
    E = surface(x, y)
    rows = [(np.log10(GRID[j]), np.log10(GRID[i]), max(E[i, j] - E.max(), -30)) for i in range(len(GRID))
            for j in range(len(GRID))]
    save("evidence.csv", rows, "logprior,lognoise,rel")


if __name__ == "__main__":
    lines()
    band()
    cover()
    evidence()
