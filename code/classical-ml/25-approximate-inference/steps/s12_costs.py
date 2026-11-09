import numpy as np
from s02_laplace import W0, grid_truth, laplace, make_data
from s03_metropolis import metropolis
from s08_vi import NODES, fit_vi

if __name__ == "__main__":
    x, y = make_data()
    _, mean, cov, log_ev = grid_truth(x, y)
    sd = np.sqrt(np.diag(cov))
    rows = []
    w, cov_l, ev_l, _ = laplace(x, y)
    rows.append(("Laplace", 20, w, np.sqrt(np.diag(cov_l)), ev_l))
    m, s, bound, nfev = fit_vi(x, y)
    rows.append(("VI", nfev * len(NODES), m, s, bound))  # each ELBO costs one likelihood per quadrature node
    for n in (2000, 20000, 200000):
        chain = metropolis(x, y, step=1.0, n=n)[0][n // 10:]
        rows.append((f"chain {n}", n, chain.mean(0), chain.std(0), None))
    print(f"grid: {W0.size} evaluations of the likelihood; every error below is against it")
    print("method        evaluations  error of mean  error of sd  error of log evidence")
    for name, cost, mu, sigma, ev in rows:
        ev_err = f"{ev - log_ev:+.4f}" if ev is not None else "none"
        print(f"{name:13s} {cost:11d}  {np.abs(mu - mean).max():13.4f}  {np.abs(sigma - sd).max():11.4f}  {ev_err:>8s}")
