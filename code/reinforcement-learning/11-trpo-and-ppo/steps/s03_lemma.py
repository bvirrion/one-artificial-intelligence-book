import numpy as np

S, GAMMA = 5, 0.9
rng = np.random.default_rng(0)
P = rng.dirichlet(np.full(S, 0.3), size=(S, 2))  # P[s, a]: distribution of the next state
R = rng.normal(0.0, 1.0, size=(S, 2))
START = np.full(S, 1 / S)


def solve(theta):
    """A softmax policy over 2 actions in each state: its policy, V, Q, A, and normalised discounted visits d."""
    pi = np.exp(theta - theta.max(axis=1, keepdims=True))
    pi /= pi.sum(axis=1, keepdims=True)
    p_pi = np.einsum("sa,sat->st", pi, P)
    v = np.linalg.solve(np.eye(S) - GAMMA * p_pi, (pi * R).sum(axis=1))
    q = R + GAMMA * P @ v
    d = (1 - GAMMA) * np.linalg.solve(np.eye(S) - GAMMA * p_pi.T, START)
    return pi, START @ v, q - v[:, None], d


def kl_max(p, q):
    return (p * np.log(p / q)).sum(axis=1).max()


def tv_max(p, q):
    return 0.5 * np.abs(p - q).sum(axis=1).max()


theta = rng.normal(0.0, 1.0, size=(S, 2))
pi, j, adv, d = solve(theta)
direction = d[:, None] * pi * adv  # the policy gradient for a tabular softmax, up to 1 / (1 - gamma)
direction /= np.linalg.norm(direction)
eps = np.abs(adv).max()
print(f"largest |A| = {eps:.3f}; the bound on |true gain - surrogate| is 4 eps gamma / (1 - gamma)^2 x (max TV)^2")
print("step   max KL   true gain   surrogate     gap    bound")
worst = 0.0
for t in (0.1, 0.3, 1.0, 3.0, 10.0):
    new_pi, new_j, _, new_d = solve(theta + t * direction)
    lemma = (new_d * (new_pi * adv).sum(axis=1)).sum() / (1 - GAMMA)  # the identity: visits of the new policy
    surrogate = (d * (new_pi * adv).sum(axis=1)).sum() / (1 - GAMMA)  # what we can compute: visits of the old one
    worst = max(worst, abs(lemma - (new_j - j)))
    bound = 4 * eps * GAMMA / (1 - GAMMA) ** 2 * tv_max(pi, new_pi) ** 2
    print(f"{t:4.1f}  {kl_max(pi, new_pi):7.4f}  {new_j - j:10.4f}  {surrogate:9.4f}  "
          f"{new_j - j - surrogate:6.4f}  {bound:7.3f}")
print(f"the lemma with the new policy's visits matches the true gain to {worst:.0e}")
