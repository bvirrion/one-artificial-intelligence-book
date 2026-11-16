"""The cart of s01 as a quadratic program over H steps. The stacked states [x_1, ..., x_H] are
S x0 + T u, so the cost is quadratic and every constraint linear in the H forces u alone."""
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize

DT, U_MAX, WALL = 0.1, 2.0, -1.0
A = np.array([[1.0, DT], [0.0, 1.0]])
B = np.array([[DT * DT / 2], [DT]])
Q, R = np.diag([1.0, 0.1]), np.array([[10.0]])


def prediction(H):
    S = np.vstack([np.linalg.matrix_power(A, k) for k in range(1, H + 1)])
    T = np.zeros((2 * H, H))
    for k in range(H):
        for j in range(k + 1):
            T[2 * k:2 * k + 2, j] = (np.linalg.matrix_power(A, k - j) @ B)[:, 0]
    return S, T


def qp(H, P):
    """G, F of the cost u'Gu + 2 x0'F u + const: stage weights Q and R, terminal weight P."""
    S, T = prediction(H)
    Qbar = block_diag(*([Q] * (H - 1) + [P]))
    return T.T @ Qbar @ T + R[0, 0] * np.eye(H), S.T @ Qbar @ T, S, T


def solve(x0, H, P, wall=True, terminal=False, soft=None):
    """The best forces under |u| <= U_MAX and, if wall, position >= WALL at every predicted
    step, by SLSQP; terminal: the cart also at rest at step H. soft: no hard wall, but a
    penalty soft * (metres past the wall)^2 per step, by L-BFGS-B."""
    G, F, S, T = qp(H, P)
    free, bounds = S @ x0, [(-U_MAX, U_MAX)] * H
    if soft:
        def cost(u):
            past = np.maximum(0.0, WALL - free[0::2] - T[0::2] @ u)
            grad = 2 * G @ u + 2 * x0 @ F - 2 * soft * T[0::2].T @ past
            return u @ G @ u + 2 * x0 @ F @ u + soft * past @ past, grad
        return minimize(cost, np.zeros(H), jac=True, method="L-BFGS-B", bounds=bounds)
    cons = []
    if wall:
        cons.append({"type": "ineq", "fun": lambda u: free[0::2] + T[0::2] @ u - WALL})
    if terminal:
        cons.append({"type": "eq", "fun": lambda u: free[-1:] + T[-1:] @ u})
    return minimize(lambda u: u @ G @ u + 2 * x0 @ F @ u, np.zeros(H), method="SLSQP",
                    bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
