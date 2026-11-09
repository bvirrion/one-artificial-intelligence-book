"""Weekend problem: audit of a chain that learned to give up, and the shaping invariance rule."""
import numpy as np

GAMMA = 0.9
N = 5  # states 0 to 4; left from 0 gives up, right from 4 delivers
COST, DELIVER, QUIT = -0.1, 1.0, -0.2
PHI = np.array([0.0, 0.5, 1.0, 1.5, 2.0])


def model(paid_on_leaving=False):
    """to[s, a] with -1 for the end, and r[s, a]. Actions: 0 left, 1 right."""
    to = np.array([[s - 1, s + 1 if s < N - 1 else -1] for s in range(N)])
    r = np.full((N, 2), COST)
    if not paid_on_leaving:
        r[0, 0] = QUIT
        r[N - 1, 1] = DELIVER
    return to, r


def solve(to, r, sweeps=500):
    q = np.zeros((N, 2))
    for _ in range(sweeps):
        v = q.max(axis=1)
        q = r + GAMMA * np.where(to >= 0, v[to], 0.0)
    return q


def shaped(to, r, phi, end=0.0):
    after = np.where(to >= 0, phi[to], end)
    return r + GAMMA * after - phi[:, None]


np.set_printoptions(precision=4, suppress=True)
to, r = model()
q = solve(to, r)
print("Q*, columns left and right:\n", q)
print("policy:", q.argmax(axis=1).tolist())
to2, r2 = model(paid_on_leaving=True)
q2 = solve(to2, r2)
print("Q*, paid on leaving:\n", q2)
print("policy, paid on leaving:", q2.argmax(axis=1).tolist())
qs = solve(to, shaped(to, r, PHI))
print("Q* shaped:\n", qs)
print("largest |Q shaped - (Q - phi)|:", float(np.abs(qs - (q - PHI[:, None])).max()))
print("policy shaped:", qs.argmax(axis=1).tolist())
bonus = np.zeros((N, 2))
bonus[:, 0] = 0.4  # a flat bonus for moving left, not a difference of potentials
qb = solve(to, r + bonus)
print("flat bonus of 0.4 on left, policy:", qb.argmax(axis=1).tolist(), "value at 2:", round(float(qb[2].max()), 4))
print("net of one left and one right:", round(2 * COST + 0.4, 4))
phi_end = solve(to, shaped(to, r, PHI, end=3.0))
print("potential 3 at the end, policy:", phi_end.argmax(axis=1).tolist())
start = 2
print("value from the middle:", round(float(q[start].max()), 4), "by hand: sum over 3 moves")
print("hand:", round(COST + GAMMA * COST + GAMMA**2 * DELIVER, 4))
s, value, power = 2, 0.0, 1.0
pi = q2.argmax(axis=1)
while s >= 0:
    value += power * r[s, pi[s]]
    power *= GAMMA
    s = to[s, pi[s]]
print("colleague's policy on the true chain, from the middle:", round(float(value), 4))
print("gap:", round(float(q[2].max() - value), 4))
