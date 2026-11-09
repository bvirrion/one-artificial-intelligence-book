"""Exercise 4: on a corridor, the order of an in-place sweep decides how many sweeps it takes."""
import numpy as np

N, GAMMA = 50, 0.99
P = np.zeros((N, 2, N))
r = np.zeros((N, 2))
for s in range(N - 1):
    P[s, 0, max(s - 1, 0)] = 1.0
    P[s, 1, s + 1] = 1.0
r[N - 2, 1] = 1.0


def in_place(order):
    v, sweeps = np.zeros(N), 0
    while True:
        change = 0.0
        for s in order:
            new = (r[s] + GAMMA * P[s] @ v).max()
            change = max(change, abs(new - v[s]))
            v[s] = new
        sweeps += 1
        if change < 1e-8:
            return sweeps, v[0]


def two_arrays():
    v, sweeps = np.zeros(N), 0
    while True:
        new = (r + GAMMA * P @ v).max(axis=1)
        sweeps += 1
        if np.abs(new - v).max() < 1e-8:
            return sweeps, new[0]
        v = new


print("two arrays:     {} sweeps, start {:.4f}".format(*two_arrays()))
print("in place, 0 up: {} sweeps, start {:.4f}".format(*in_place(range(N))))
print("in place, down: {} sweeps, start {:.4f}".format(*in_place(range(N - 1, -1, -1))))
print("exact start:", round(GAMMA ** (N - 2), 4))
