import numpy as np


def evaluate(P, r, pi, gamma):
    """V of a stochastic policy pi (S, A) by one linear solve; P (S, A, S), r (S, A)."""
    P_pi = np.einsum("sa,sat->st", pi, P)
    r_pi = (pi * r).sum(1)
    return np.linalg.solve(np.eye(len(r)) - gamma * P_pi, r_pi)


def evaluate_iterative(P, r, pi, gamma, tol=1e-12):
    V = np.zeros(len(r))
    while True:
        V_new = (pi * (r + gamma * P @ V)).sum(1)
        if np.abs(V_new - V).max() < tol:
            return V_new
        V = V_new
