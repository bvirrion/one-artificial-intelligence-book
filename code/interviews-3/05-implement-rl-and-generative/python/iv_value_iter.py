import numpy as np


def value_iteration(P, r, gamma, tol=1e-10):
    """(V*, greedy policy) for P (S, A, S) and r (S, A). Stops when the Bellman update
    moves V by less than tol * (1 - gamma) / gamma, so |V - V*| < tol."""
    V = np.zeros(P.shape[0])
    while True:
        Q = r + gamma * P @ V  # (S, A)
        V_new = Q.max(1)
        done = np.abs(V_new - V).max() < tol * (1 - gamma) / gamma
        V = V_new
        if done:
            return V, (r + gamma * P @ V).argmax(1)
