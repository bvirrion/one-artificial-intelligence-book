"""Iterative LQR: a backward pass of the Riccati recursion on the dynamics and cost expanded
about the current trajectory, then a forward pass that applies the new feedback law to the
true dynamics, with a line search. A torque planned at its limit gets no feedback."""
import numpy as np
from pendopt import LIMIT, derivatives, rollout


def backward(xs, u, mu):
    vx, vxx, k, K = np.zeros(2), np.zeros((2, 2)), np.zeros(len(u)), np.zeros((len(u), 2))
    for t in reversed(range(len(u))):
        fx, fu, lx, lxx = derivatives(xs[t])
        qx, qu = lx + fx.T @ vx, 0.002 * u[t] + fu @ vx
        qxx, quu, qux = lxx + fx.T @ vxx @ fx, 0.002 + fu @ vxx @ fu + mu, fu @ vxx @ fx
        if quu <= 0:
            return None
        k[t] = np.clip(u[t] - qu / quu, -LIMIT, LIMIT) - u[t]      # the box's 1-D minimiser
        K[t] = 0.0 if abs(u[t] + k[t]) >= LIMIT else -qux / quu
        vx = qx + K[t] * quu * k[t] + K[t] * qu + qux * k[t]
        vxx = qxx + quu * np.outer(K[t], K[t]) + np.outer(K[t], qux) + np.outer(qux, K[t])
    return k, K


def ilqr(x0, u, iterations=100, tol=1e-6):
    """Improve the torques u from x0. Returns u, the cost after each iteration, and whether it
    converged (a full step that gains less than tol) within the cap of iterations."""
    mu = 1e-3
    xs, cost = rollout(x0, u)
    history = [cost]
    for _ in range(iterations):
        gains = backward(xs, u, mu)
        if gains is None:
            mu *= 10
            continue
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
            new_u, x = np.empty_like(u), np.asarray(x0, float)
            for t in range(len(u)):
                new_u[t] = np.clip(u[t] + alpha * gains[0][t] + gains[1][t] @ (x - xs[t]),
                                   -LIMIT, LIMIT)
                x = rollout(x, new_u[t:t + 1])[0][-1]
            new_xs, new_cost = rollout(x0, new_u)
            if new_cost < cost:
                break
        else:
            mu *= 10
            history.append(cost)
            continue
        done = alpha == 1.0 and cost - new_cost < tol * max(1.0, cost)
        u, xs, cost, mu = new_u, new_xs, new_cost, max(mu / 10, 1e-6)
        history.append(cost)
        if done:
            return u, history, True
    return u, history, False
