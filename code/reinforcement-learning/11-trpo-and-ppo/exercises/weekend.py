"""Weekend problem: the performance difference lemma, the surrogate and TRPO's bound, on a two-state MDP by hand."""
import numpy as np

GAMMA = 0.9
# states 0 and 1; action 0 stays, action 1 switches; the reward is 1 for every move made from state 1; start in state 0
P = np.zeros((2, 2, 2))
P[0, 0, 0] = P[0, 1, 1] = P[1, 0, 1] = P[1, 1, 0] = 1.0
R = np.array([[0.0, 0.0], [1.0, 1.0]])
START = np.array([1.0, 0.0])


def solve(pi):
    p_pi = np.einsum("sa,sat->st", pi, P)
    v = np.linalg.solve(np.eye(2) - GAMMA * p_pi, (pi * R).sum(axis=1))
    q = R + GAMMA * P @ v
    rho = np.linalg.solve(np.eye(2) - GAMMA * p_pi.T, START)  # unnormalised discounted visits
    return v, q, q - v[:, None], rho


old = np.array([[0.5, 0.5], [0.5, 0.5]])
new = np.array([[0.2, 0.8], [0.5, 0.5]])  # only state 0 changes: switch more often
v, q, adv, rho = solve(old)
v_new, _, _, rho_new = solve(new)
eta, eta_new = START @ v, START @ v_new
expected_adv = (new * adv).sum(axis=1)  # E_{a ~ new}[A_old(s, a)] in each state
print(f"old: V {v.round(4)}, Q {q.round(4).tolist()}, A {adv.round(4).tolist()}, visits {rho.round(4)}")
print(f"eta old {eta:.4f}, new {eta_new:.4f}, gain {eta_new - eta:.4f}")
print(f"advantage of the new policy under the old one, per state: {expected_adv.round(4)}")
print(f"lemma (new visits {rho_new.round(4)}): {rho_new @ expected_adv:.4f}; "
      f"surrogate (old visits): {rho @ expected_adv:.4f}")
eps = np.abs(adv).max()
alpha = 0.5 * np.abs(new - old).sum(axis=1).max()
kl = (old * np.log(old / new)).sum(axis=1).max()
c = 4 * eps * GAMMA / (1 - GAMMA) ** 2
print(f"eps {eps:.4f}, alpha (max TV) {alpha:.2f}, max KL(old || new) {kl:.4f}, C {c:.2f}")
print(f"bound C alpha^2 {c * alpha**2:.2f}; KL form C KL {c * kl:.2f}; "
      f"|gain - surrogate| {abs(eta_new - eta - rho @ expected_adv):.4f}")
for x in (0.55, 0.6, 0.7):
    small = np.array([[1 - x, x], [0.5, 0.5]])
    _, _, _, r_s = solve(small)
    e_s = START @ solve(small)[0] - eta
    s_s = rho @ (small * adv).sum(axis=1)
    a_s = 0.5 * np.abs(small - old).sum(axis=1).max()
    print(f"switch {x:.2f} in state 0: gain {e_s:.4f}, surrogate {s_s:.4f}, bound {c * a_s**2:.4f}, "
          f"guaranteed {s_s - c * a_s**2:.4f}")
# the best step the bound allows: surrogate 5.5 * 0.9 * d (d = x - 0.5), bound C d^2; maximise the difference
slope = rho[0] * 2 * adv[0, 1]
best = slope / (2 * c)
small = np.array([[0.5 - best, 0.5 + best], [0.5, 0.5]])
gain_best = START @ solve(small)[0] - eta
print(f"surrogate slope {slope:.2f}; best step d = {best:.4f} (switch {0.5 + best:.4f}), "
      f"guaranteed {slope**2 / (4 * c):.4f}, "
      f"true gain {gain_best:.4f}, KL {(old * np.log(old / small)).sum(axis=1).max():.6f}")
