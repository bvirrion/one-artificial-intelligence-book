"""Exercise 8: tabular soft Q-learning from sampled next states on the icy grid, alpha 0.3, horizon 10: each Q_t(s, a)
is the mean of r + V_t+1(s') over 2,000 sampled s'. Compared with both backups."""
import numpy as np
from _load import load

ns = load("s09_sac.py")
P, R, start, goal = ns["grid"](0.3)
alpha, T, rng, n = 0.3, 10, np.random.default_rng(0), 2000
V = np.zeros(len(P))
learnt = []
for _ in range(T):
    Q = np.zeros_like(R)
    for s in range(len(P)):
        for a in range(4):
            Q[s, a] = R[s, a] + V[rng.choice(len(P), size=n, p=P[s, a])].mean()
    V = alpha * ns["logsumexp"](Q / alpha, 1)
    learnt.append(Q)
fixed = ns["soft_backup_tables"](P, R, T, alpha)[0][0]
V_exact, policies, _ = ns["inference"](P, R, T, alpha)
exact = np.log(policies[0]) * alpha + V_exact[:, None]  # Q_0 of exact inference, from its policy and value
print(f"Q_0 from samples against the fixed-dynamics backup: largest gap {np.abs(learnt[-1] - fixed).max():.3f}")
print(f"against exact inference: largest gap {np.abs(learnt[-1] - exact).max():.3f}")
print(f"at the start, moving right: samples {learnt[-1][start, 1]:.3f}, fixed {fixed[start, 1]:.3f}, exact "
      f"{exact[start, 1]:.3f}")
