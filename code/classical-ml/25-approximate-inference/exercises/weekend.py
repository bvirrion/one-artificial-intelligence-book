"""Weekend problem: three answers to one posterior; the mean-field ratio 1 - rho^2, measured and used."""
import numpy as np
from s02_laplace import grid_truth, make_data
from s03_metropolis import metropolis
from s07_cavi import MEAN, cavi
from s08_vi import fit_vi
from s10_two_modes import CENTRES, SPREAD


def part_ii():
    """Sweeps CAVI needs: each sweep multiplies the error by rho^2; predicted against measured."""
    out = {}
    for rho in (0.5, 0.9, 0.99):
        _, var, sweeps = cavi(rho)
        e2 = 5.0 - MEAN[1]  # the start's error in m2
        # sweep k moves m1 by e2 rho^(2k-3) (1 - rho^2), the larger of the two moves; stop below 1e-10
        predicted = int((3 + np.log(1e-10 / (e2 * (1 - rho**2))) / np.log(rho)) // 2) + 1
        out[rho] = (round(var[0], 4), sweeps, predicted)
    return out


def part_iii():
    """Chain length at which Metropolis, averaged over 10 seeds, beats VI's error in the sd and in the mean."""
    x, y = make_data()
    _, mean, cov, _ = grid_truth(x, y)
    sd = np.sqrt(np.diag(cov))
    m, s, _, _ = fit_vi(x, y)
    vi = (np.abs(m - mean).max(), np.abs(s - sd).max())
    rows = {}
    for n in (1000, 3000, 10000, 30000):
        errs = []
        for seed in range(10):
            chain = metropolis(x, y, step=1.0, n=n, seed=seed)[0][n // 10:]
            errs.append((np.abs(chain.mean(0) - mean).max(), np.abs(chain.std(0) - sd).max()))
        rows[n] = tuple(np.round(np.mean(errs, axis=0), 4).tolist())
    return tuple(np.round(vi, 4).tolist()), rows


def part_iv():
    """The other KL, KL(p || q): a factorised Gaussian then matches the marginal moments."""
    sd1 = np.sqrt((CENTRES[:, 0] ** 2).mean() + SPREAD**2)  # first coordinate of the two-bump target
    dens_q = 1 / (2 * np.pi * sd1 * SPREAD)  # q's density at its own mean (0, 0)
    dens_p = np.exp(-9 / (2 * SPREAD**2)) / (2 * np.pi * SPREAD**2)  # the target's density there
    return round(sd1, 3), f"{dens_q:.3f}", f"{dens_p:.1e}"


def main():
    return part_ii(), part_iii(), part_iv()


if __name__ == "__main__":
    print(main())
