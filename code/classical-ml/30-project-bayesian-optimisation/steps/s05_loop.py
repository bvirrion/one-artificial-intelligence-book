import numpy as np
from s01_objective import objective, settings
from s03_surrogate import Surrogate
from s04_ei import expected_improvement


def propose(gp, U, v, rng, acquisition=expected_improvement):
    """The best of 2 000 random points and 500 small steps from the incumbent, by the acquisition function."""
    d = U.shape[1]
    C = np.vstack([rng.random((2000, d)), np.clip(U[v.argmax()] + 0.05 * rng.normal(size=(500, d)), 0, 1)])
    mean, sd = gp.predict(C)
    return C[np.argmax(acquisition(mean, sd, v.max()))]


def bayes_opt(seed, tries=40, start=8, log=True, acquisition=expected_improvement, U0=None, surrogate=Surrogate):
    """8 random tries, then one try at a time where the acquisition function is highest."""
    rng = np.random.default_rng(seed)
    U = rng.random((start, 4)) if U0 is None else U0
    v = np.array([objective(u, log) for u in U])
    while len(v) < tries:
        u = propose(surrogate(U, v), U, v, rng, acquisition)
        U, v = np.vstack([U, u]), np.append(v, objective(u, log))
    return U, v


if __name__ == "__main__":
    U, v = bayes_opt(0)
    print("seed 0: the same 8 random tries as random search, then 32 chosen by expected improvement")
    print("try   learning_rate   max_depth   min_child_weight   reg_lambda   CV AUC   best")
    for i, u in enumerate(U):
        s = settings(u)
        print(f"{i + 1:3d}   {s['learning_rate']:13.4f}   {s['max_depth']:9d}   {s['min_child_weight']:16.3f}"
              f"   {s['reg_lambda']:10.3f}   {v[i]:.4f}   {v[:i + 1].max():.4f}")
    gp = Surrogate(U, v)
    print(f"last surrogate: length-scale {gp.length}, noise {gp.noise}")
