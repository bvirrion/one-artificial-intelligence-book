"""Direct collocation: the 100 angles, 100 speeds and 100 torques are all variables, and the
simulator's step becomes 200 equality constraints, one per state and step. SLSQP starts from a
straight line from hanging to upright, which breaks every constraint, and repairs them as it
lowers the cost. Speeds are bounded by the simulator's 8 rad/s, torques by the motor's 2."""
import numpy as np
from pendopt import DT, rollout, wrap
from scipy.optimize import minimize

N, X0 = 100, np.array([np.pi, 0.0])
i = np.arange(N)


def before(z):
    """The state at the start of each step: X0, then the first N - 1 variables' states."""
    return np.r_[X0[0], z[:N - 1]], np.r_[X0[1], z[N:2 * N - 1]]


def cost(z):
    th, om = before(z)
    grad = np.zeros_like(z)
    grad[:N - 1], grad[N:2 * N - 1] = 2 * wrap(th[1:]), 0.2 * om[1:]
    grad[2 * N:] = 0.002 * z[2 * N:]
    return (wrap(th) ** 2).sum() + 0.1 * (om**2).sum() + 0.001 * (z[2 * N:] ** 2).sum(), grad


def defects(z):
    th, om = before(z)
    speed = om + DT * (15 * np.sin(th) + 3 * z[2 * N:])
    return np.r_[z[N:2 * N] - speed, z[:N] - th - DT * speed]


def jacobian(z):
    th, _ = before(z)
    J, c = np.zeros((2 * N, 3 * N)), 15 * np.cos(th[1:])
    J[i, N + i], J[i[1:], N + i[1:] - 1] = 1, -1                    # speed rows
    J[i[1:], i[1:] - 1], J[i, 2 * N + i] = -DT * c, -3 * DT
    J[N + i, i], J[N + i[1:], i[1:] - 1] = 1, -1 - DT * DT * c       # angle rows
    J[N + i[1:], N + i[1:] - 1], J[N + i, 2 * N + i] = -DT, -3 * DT * DT
    return J


line = np.r_[np.linspace(np.pi, 0, N + 1)[1:], np.full(N, -np.pi / (N * DT)), np.zeros(N)]
costs = []
out = minimize(cost, line, jac=True, method="SLSQP",
               callback=lambda z: costs.append(cost(z)[0]),
               bounds=[(None, None)] * N + [(-8, 8)] * N + [(-2, 2)] * N,
               constraints=[{"type": "eq", "fun": defects, "jac": jacobian}],
               options={"maxiter": 500, "ftol": 1e-9})
print(f"the straight line: cost {cost(line)[0]:.1f}, "
      f"largest defect {np.abs(defects(line)).max():.2f}")
for it in (1, 5, 10, 20, 50):
    print(f"collocation, iteration {it:3d}: cost {costs[it - 1]:6.1f}")
print(f"{out.message} after {out.nit} iterations:")
print(f"  cost {out.fun:.1f}, largest defect {np.abs(defects(out.x)).max():.1e}")
xs, simulated = rollout(X0, out.x[2 * N:])
print(f"its torques replayed in the simulator: cost {simulated:.1f}; at 5 s, "
      f"{np.degrees(abs(wrap(xs[-1, 0]))):.1f} deg from the top")
