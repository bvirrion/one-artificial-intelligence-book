"""Linear tools of chapter 13: a discrete model linearised by central differences, the
controllability matrix, and the discrete linear-quadratic regulator by Riccati iteration."""
import numpy as np


def linearise(step, x0, u0, h=1e-6):
    """A, B of x' = step(x, u) about (x0, u0): x' - x0' ~ A (x - x0) + B (u - u0)."""
    x0, u0 = np.asarray(x0, float), np.atleast_1d(np.asarray(u0, float))
    A = np.stack([(step(x0 + h * e, u0) - step(x0 - h * e, u0)) / (2 * h)
                  for e in np.eye(len(x0))], 1)
    B = np.stack([(step(x0, u0 + h * e) - step(x0, u0 - h * e)) / (2 * h)
                  for e in np.eye(len(u0))], 1)
    return A, B


def controllability(A, B):
    """[B, AB, ..., A^(n-1) B]: full rank n when every state can be reached."""
    blocks, M = [], B
    for _ in range(len(A)):
        blocks.append(M)
        M = A @ M
    return np.hstack(blocks)


def dlqr(A, B, Q, R, tol=1e-10, max_iter=100_000):
    """Iterate P <- Q + A'PA - A'PB (R + B'PB)^-1 B'PA to a fixed point. Returns the gain K
    of u = -K x, P, and the number of iterations."""
    P = np.array(Q, float)
    for k in range(1, max_iter + 1):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        new = Q + A.T @ P @ (A - B @ K)
        if np.abs(new - P).max() < tol * max(1.0, np.abs(P).max()):
            return K, new, k
        P = new
    raise RuntimeError("Riccati iteration did not converge")
