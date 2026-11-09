"""One step on y = A B x, by the formula; the fall against the first-order prediction; and a flat start."""
import numpy as np


def loss(A, B, x, y):
    e = A @ B @ x - y
    return e @ e


def grads(A, B, x, y):
    e = A @ B @ x - y
    return 2 * np.outer(e, B @ x), 2 * np.outer(A.T @ e, x)


def fall(A, B, x, y, eta):
    GA, GB = grads(A, B, x, y)
    actual = loss(A, B, x, y) - loss(A - eta * GA, B - eta * GB, x, y)
    predicted = eta * ((GA * GA).sum() + (GB * GB).sum())
    return actual, predicted


A0, B0 = np.eye(2), np.eye(2)
X0, Y0 = np.array([1.0, 2.0]), np.array([2.0, 0.0])

if __name__ == "__main__":
    e = A0 @ B0 @ X0 - Y0
    print("e:", e, " L:", e @ e)
    GA, GB = grads(A0, B0, X0, Y0)
    print("grad A:\n", GA, "\ngrad B:\n", GB)
    A1, B1 = A0 - 0.01 * GA, B0 - 0.01 * GB
    print("new A:\n", A1, "\nnew B:\n", B1)
    print("new e:", (A1 @ B1 @ X0 - Y0).round(6), " new L:", loss(A1, B1, X0, Y0).round(6))
    print("  eta      fall  predicted      gap  gap fell by")
    last = None
    for eta in (0.01, 0.005, 0.0025, 0.00125):
        actual, predicted = fall(A0, B0, X0, Y0, eta)
        gap = predicted - actual
        note = "" if last is None else f"{last / gap:13.2f}"
        print(f"{eta:7.5f} {actual:9.6f} {predicted:10.6f} {gap:8.6f}{note}")
        last = gap
    best = max(np.linspace(0.001, 0.1, 100), key=lambda eta: fall(A0, B0, X0, Y0, eta)[0])
    print("best eta on a grid of 100:", best.round(3), " its fall:", fall(A0, B0, X0, Y0, best)[0].round(4))
    eta = 0.01
    A_seq = A0 - eta * grads(A0, B0, X0, Y0)[0]
    B_seq = B0 - eta * grads(A_seq, B0, X0, Y0)[1]
    print("A then B, new L:", loss(A_seq, B_seq, X0, Y0).round(6))
    Z = np.zeros((2, 2))
    GA, GB = grads(Z, Z, X0, Y0)
    print("start at zero: L", loss(Z, Z, X0, Y0), " largest gradient entry", max(np.abs(GA).max(), np.abs(GB).max()))
    rng = np.random.default_rng(0)
    for scale in (0.0, 0.001, 0.1):
        A, B = scale * rng.normal(size=(2, 2)), scale * rng.normal(size=(2, 2))
        trail = []
        for step in range(301):
            if step in (0, 100, 200, 300):
                trail.append(round(float(loss(A, B, X0, Y0)), 4))
            GA, GB = grads(A, B, X0, Y0)
            A, B = A - 0.01 * GA, B - 0.01 * GB
        print(f"start of size {scale}: L at steps 0, 100, 200, 300:", trail)
