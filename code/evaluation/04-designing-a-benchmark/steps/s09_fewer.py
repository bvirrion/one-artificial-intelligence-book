import numpy as np
from bench import benchmark
from irt import fit_2pl, fit_theta, p_pass
from population import matrix, population

X = matrix(benchmark(seed=1), population())
rng = np.random.default_rng(0)
err = {"100 at random, their mean": [], "100 chosen by IRT, IRT estimate": [],
       "100 at random, IRT estimate": [], "100 live items at random, mean": []}
for m in range(len(X)):  # learn the items from the other 11 models; predict model m
    rest, true = np.delete(X, m, axis=0), X[m].mean()
    theta, a, b = fit_2pl(rest)
    info = (a**2 * p_pass(theta, a, b) * (1 - p_pass(theta, a, b))).mean(axis=0)
    top = np.argsort(-info)[:100]  # the most informative items for this population
    t = fit_theta(X[m, top], a[top], b[top])
    err["100 chosen by IRT, IRT estimate"].append(abs(p_pass(t, a, b).mean() - true))
    q = rest.mean(axis=0)
    live, sure = np.flatnonzero((q > 0) & (q < 1)), np.sum(q == 1)
    for _ in range(10):
        s = rng.choice(400, 100, replace=False)
        err["100 at random, their mean"].append(abs(X[m, s].mean() - true))
        t = fit_theta(X[m, s], a[s], b[s])
        err["100 at random, IRT estimate"].append(abs(p_pass(t, a, b).mean() - true))
        s = rng.choice(live, 100, replace=False)  # items the 11 neither all pass nor all fail
        est = (sure + len(live) * X[m, s].mean()) / 400
        err["100 live items at random, mean"].append(abs(est - true))
for name, e in err.items():
    print(f"{name:<34} mean error of the full score {np.mean(e):.4f}")
