import numpy as np
from s02_laplace import grid_truth, log_joint, make_data


def metropolis(x, y, step, n=20000, start=(0.0, 0.0), seed=0):
    """Random-walk Metropolis: propose w + step * N(0, I), accept with probability min(1, ratio of posteriors)."""
    rng = np.random.default_rng(seed)
    w, lp = np.array(start), log_joint(*start, x, y)
    chain, accepted = np.empty((n, 2)), 0
    for t in range(n):
        proposal = w + step * rng.normal(size=2)
        lq = log_joint(*proposal, x, y)
        if np.log(rng.random()) < lq - lp:  # the proposal is symmetric, so only the target's ratio counts
            w, lp, accepted = proposal, lq, accepted + 1
        chain[t] = w
    return chain, accepted / n


if __name__ == "__main__":
    x, y = make_data()
    _, mean, cov, _ = grid_truth(x, y)
    chain, rate = metropolis(x, y, step=1.0)
    kept = chain[1000:]  # the first 1000 states still remember the start
    print(f"step 1.0: acceptance {rate:.3f}; 19000 states kept")
    print(f"chain mean {np.round(kept.mean(0), 3)}, sd {np.round(kept.std(0), 3)}")
    print(f"grid  mean {np.round(mean, 3)}, sd {np.round(np.sqrt(np.diag(cov)), 3)}")
