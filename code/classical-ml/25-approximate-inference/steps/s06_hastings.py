import numpy as np
from s02_laplace import grid_truth, log_joint, make_data

DRIFT = np.array([0.0, 0.4])  # the proposal leans towards larger slopes: it is not symmetric


def drifting_chain(x, y, correct, step=1.0, n=40000, seed=0):
    rng = np.random.default_rng(seed)
    w, lp, chain = np.zeros(2), log_joint(0.0, 0.0, x, y), np.empty((n, 2))
    log_q = lambda to, frm: -np.sum((to - frm - DRIFT) ** 2) / (2 * step**2)  # noqa: E731, log q(to | frm) + const
    for t in range(n):
        proposal = w + DRIFT + step * rng.normal(size=2)
        lq = log_joint(*proposal, x, y)
        ratio = lq - lp + (log_q(w, proposal) - log_q(proposal, w) if correct else 0.0)  # Hastings's correction
        if np.log(rng.random()) < ratio:
            w, lp = proposal, lq
        chain[t] = w
    return chain[2000:]


if __name__ == "__main__":
    x, y = make_data()
    _, mean, cov, _ = grid_truth(x, y)
    print(f"grid              : mean {np.round(mean, 3)}, sd {np.round(np.sqrt(np.diag(cov)), 3)}")
    for name, correct in (("without correction", False), ("with correction", True)):
        chain = drifting_chain(x, y, correct)
        print(f"{name:18s}: mean {np.round(chain.mean(0), 3)}, sd {np.round(chain.std(0), 3)}")
