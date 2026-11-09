"""Weekend problem: a warehouse robot with three battery levels, and the sweeps-to-horizon rule."""
import numpy as np

WORK, CHARGE = 0, 1
FAIL = 0.5  # chance that a shift drops the battery by one level


def model(tow=10.0):
    """States 0, 1, 2 are battery levels. Working on empty costs a tow, and the robot comes back full."""
    P, r = np.zeros((3, 2, 3)), np.zeros((3, 2))
    P[0, WORK, 2] = 1.0
    r[0, WORK] = -tow
    for b in (1, 2):
        P[b, WORK, b - 1], P[b, WORK, b] = FAIL, 1 - FAIL
        r[b, WORK] = 1.0
    for b in (0, 1, 2):
        P[b, CHARGE, min(b + 1, 2)] = 1.0
    return P, r


def value_iteration(P, r, gamma, eps):
    """Sweeps until the error against a very precise V* is below eps."""
    star = np.zeros(3)
    for _ in range(int(40 / (1 - gamma))):
        star = (r + gamma * P @ star).max(axis=1)
    v, sweeps = np.zeros(3), 0
    while np.abs(v - star).max() >= eps:
        v = (r + gamma * P @ v).max(axis=1)
        sweeps += 1
    return v, star, sweeps


def value_of(P, r, policy, gamma):
    s = np.arange(3)
    return np.linalg.solve(np.eye(3) - gamma * P[s, policy], r[s, policy])


if __name__ == "__main__":
    P, r = model()
    v = np.zeros(3)
    for k in (1, 2, 3):
        v = (r + 0.9 * P @ v).max(axis=1)
        print(f"sweep {k}:", np.round(v, 4))
    print("charge at 0, work above, gamma 0.9:", np.round(value_of(P, r, np.array([1, 0, 0]), 0.9), 3))
    print("charge at 0 and 1, work at 2:      ", np.round(value_of(P, r, np.array([1, 1, 0]), 0.9), 3))
    print("work everywhere:                   ", np.round(value_of(P, r, np.array([0, 0, 0]), 0.9), 3))
    for gamma in (0.5, 0.9, 0.95, 0.99):
        _, star, _ = value_iteration(P, r, gamma, 1e-3)
        print(f"gamma {gamma}: V*", np.round(star, 3), "policy", (r + gamma * P @ star).argmax(axis=1))
    print("gamma   eps     sweeps   H ln(1/eps)   H ln(c0/eps)")
    for gamma in (0.9, 0.99):
        for eps in (1e-1, 1e-3, 1e-6):
            _, star, sweeps = value_iteration(P, r, gamma, eps)
            c0 = np.abs(star).max()
            h = 1 / (1 - gamma)
            print(f"{gamma:5.2f} {eps:6.0e} {sweeps:8d} {h * np.log(1 / eps):13.0f} {h * np.log(c0 / eps):14.0f}")
    print("gamma 0.9: sweep, error, bound 2 gamma error / (1 - gamma), real loss")
    gamma = 0.9
    star = value_iteration(P, r, gamma, 1e-6)[1]
    v = np.zeros(3)
    for sweep in range(1, 9):
        v = (r + gamma * P @ v).max(axis=1)
        policy = (r + gamma * P @ v).argmax(axis=1)
        error = np.abs(v - star).max()
        loss = np.abs(star - value_of(P, r, policy, gamma)).max()
        print(f"{sweep:3d} {error:7.3f} {2 * gamma * error / (1 - gamma):8.3f} {loss:7.3f}  policy {policy}")
    print("tow at which working on empty becomes best, gamma 0.9:")
    low, high = 0.0, 10.0
    for _ in range(60):
        tow = (low + high) / 2
        P, r = model(tow)
        star = value_iteration(P, r, 0.9, 1e-9)[1]
        low, high = (tow, high) if (r + 0.9 * P @ star).argmax(axis=1)[0] == WORK else (low, tow)
    print(round(tow, 4))
    P, r = model(0.4)
    star = value_iteration(P, r, 0.9, 1e-6)[1]
    print("tow 0.4: V*", np.round(star, 3), "policy", (r + 0.9 * P @ star).argmax(axis=1))
    v = np.zeros(3)
    for sweep in range(1, 9):
        v = (r + 0.9 * P @ v).max(axis=1)
        policy = (r + 0.9 * P @ v).argmax(axis=1)
        error = np.abs(v - star).max()
        loss = np.abs(star - value_of(P, r, policy, 0.9)).max()
        print(f"{sweep:3d} {error:7.3f} {2 * 0.9 * error / 0.1:8.3f} {loss:7.3f}  policy {policy}")
