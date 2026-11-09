"""Exercise 7: the gradient of the demonstrations' log-likelihood, by finite differences, against the expert's
feature counts minus the model's."""
import numpy as np
from _load import load

np.set_printoptions(suppress=True)

ns = load("s04_maxent.py")
NEXT, soft_policy, visitation = ns["NEXT"], ns["soft_policy"], ns["visitation"]
phi = ns["features"](ns["make_map"](0))
starts = np.random.default_rng(0).choice(63, 20, replace=False)
demos = ns["demonstrate"](phi @ ns["TRUE_W"], starts)


def log_likelihood(w):
    """Mean over the demonstrations of log P(path | w): each step's probability sums the actions that lead there."""
    policy, total = soft_policy(phi @ w), 0.0
    for path in demos:
        for t, (s, s_next) in enumerate(zip(path, path[1:], strict=False)):
            total += np.log(policy[t, s, NEXT[s] == s_next].sum())
    return total / len(demos)


for w in (np.zeros(3), ns["TRUE_W"], np.array([-1.0, -2.4, -8.4])):
    analytic = ns["expert_counts"](demos, phi) - visitation(soft_policy(phi @ w), starts).sum(0) @ phi
    h = 1e-5
    numeric = np.array([(log_likelihood(w + h * e) - log_likelihood(w - h * e)) / (2 * h) for e in np.eye(3)])
    print(f"w {w}: log-likelihood {log_likelihood(w):8.3f}; expert minus model {np.round(analytic, 4)}; "
          f"finite differences {np.round(numeric, 4)}")
