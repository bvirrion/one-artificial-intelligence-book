"""Weekend problem: the rollout error bound, on a thermostat and on the pendulum's measured numbers."""
import numpy as np


def bound(eps, lip, k):
    """eps (L^k - 1) / (L - 1): the k-step error of a model whose one-step error is at most eps, when the true step
    is L-Lipschitz; k eps when L = 1."""
    return k * eps if lip == 1 else eps * (lip**k - 1) / (lip - 1)


# Part I: a room that loses a tenth of its excess heat each step, T' = T + 0.1 (5 - T) + 0.5 u.
eps = 0.05
for lip in (0.9, 1.0, 1.1):
    print(f"thermostat, L = {lip}: bound after 1, 5, 20, 100 steps:",
          " ".join(f"{bound(eps, lip, k):.3f}" for k in (1, 5, 20, 100)),
          f"; limit {eps / (1 - lip):.3f}" if lip < 1 else "")
T_true = T_model = 20.0
gaps = []
for _ in range(100):  # a model whose step is off by exactly eps, always in the same direction: the worst case
    T_true = T_true + 0.1 * (5 - T_true)
    T_model = T_model + 0.1 * (5 - T_model) + eps
    gaps.append(T_model - T_true)
print("thermostat model off by +0.05 each step: gap after 1, 5, 20, 100 steps:",
      " ".join(f"{gaps[k - 1]:.3f}" for k in (1, 5, 20, 100)))

# Part III: the pendulum step: speed' = speed + (15 sin(angle) + 3u) 0.05; angle' = angle + 0.05 speed'.
for name, theta in (("upright", 0.0), ("hanging", np.pi)):
    c = 0.75 * np.cos(theta)
    jac = np.array([[1 + 0.05 * c, 0.05], [c, 1.0]])
    eig = np.linalg.eigvals(jac)
    print(f"{name}: Jacobian {np.round(jac, 4).tolist()}; eigenvalues {np.round(eig, 3)}; |eigenvalues| "
          f"{np.round(np.abs(eig), 3)}; spectral norm {np.linalg.norm(jac, 2):.3f}")
lip = np.linalg.norm(np.array([[1.0375, 0.05], [0.75, 1.0]]), 2)
eps = 0.02  # the delta model's one-step error in speed, rad/s, from s02; the angle's is ten times smaller
for k in (1, 5, 10, 15, 30, 100):
    print(f"k = {k:3d}: bound {bound(eps, lip, k):12.4g} (in degrees {np.degrees(bound(eps, lip, k)):12.4g}); "
          f"with the growth 1.213 of the upright eigenvalue {np.degrees(bound(eps, 1.213, k)):10.4g} degrees")
for lipschitz in (lip, 1.213):
    k = next(k for k in range(1, 200) if bound(eps, lipschitz, k) > np.pi)
    print(f"L = {lipschitz:.3f}: the bound first exceeds pi at k = {k}")
print("measured median angle error (s03, change model): 0.1 0.2 0.3 1.0 4.1 degrees at k = 1 5 10 30 100")
