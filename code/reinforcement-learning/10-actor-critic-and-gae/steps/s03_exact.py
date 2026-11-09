import numpy as np

S, GAMMA, END = 5, 0.95, 0.1  # five states; every move ends the episode with chance 0.1
rng = np.random.default_rng(0)
P = rng.dirichlet(np.full(S, 0.3), size=(S, 2))  # P[s, a] is the distribution of the next state
R = rng.normal(0.0, 1.0, size=(S, 2))  # mean reward; each reward also has noise of sd 1
PI = np.full((S, 2), 0.5)  # the policy being evaluated: a coin at every state
KEEP = GAMMA * (1 - END)

p_pi = np.einsum("sa,sat->st", PI, P)
V = np.linalg.solve(np.eye(S) - KEEP * p_pi, (PI * R).sum(axis=1))
A = R + KEEP * P @ V - V[:, None]  # the true advantage
V_HAT = V + rng.normal(0.0, 2.0, S)  # a critic that is wrong by about 2 at every state


def expected_gae(lam):
    """E[GAE | state 0, first action], exactly: the mean TD error at step k, weighted by (gamma lam)^k."""
    first = R[0] + KEEP * P[0] @ V_HAT - V_HAT[0]
    later = (PI * R).sum(axis=1) + KEEP * p_pi @ V_HAT - V_HAT  # the mean TD error from each state
    return first + lam * KEEP * P[0] @ np.linalg.solve(np.eye(S) - lam * KEEP * p_pi, later)


def sampled_gae(lam, first_action, runs=20000, horizon=150):
    s, alive, total = np.zeros(runs, int), np.ones(runs, bool), np.zeros(runs)
    for t in range(horizon):
        a = np.full(runs, first_action) if t == 0 else (rng.random(runs) < PI[s, 1]).astype(int)
        r = R[s, a] + rng.normal(0.0, 1.0, runs)
        s2 = (P[s, a].cumsum(axis=1) > rng.random(runs)[:, None]).argmax(axis=1)
        ended = rng.random(runs) < END
        total += alive * (GAMMA * lam) ** t * (r + GAMMA * ~ended * V_HAT[s2] - V_HAT[s])
        alive &= ~ended
        s = s2
    return total


print("GAE for each first action at state 0, with a critic wrong by about 2 at every state")
print("bias^2: the error's part that differs between the actions, exact; variance: 20,000 episodes each")
print("lambda   bias^2   variance")
for lam in (0.0, 0.5, 0.8, 0.9, 0.95, 1.0):
    err = expected_gae(lam) - A[0]
    bias2 = PI[0] @ (err - PI[0] @ err) ** 2
    var = sum(PI[0, a] * sampled_gae(lam, a).var() for a in (0, 1))
    print(f"{lam:6.2f}  {bias2:7.4f}  {var:9.3f}")
