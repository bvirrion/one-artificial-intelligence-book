import numpy as np


def memory(n, rng):
    """Transitions from 2**n episodes of random moves, plus one success. Each is (state, action).
    Action 1 moves right; action 0 ends the episode with nothing. Right from the last state pays 1."""
    stored = []
    for _ in range(2**n):
        s = 0
        while True:
            a = int(rng.integers(2))
            stored.append((s, a))
            if a == 0 or s == n - 1:
                break
            s += 1
    stored += [(s, 1) for s in range(n)]
    return np.array(stored)


def learn(n, how, seed, alpha=0.25, cap=200000):
    """Q-learning updates from the memory until Q is within 1e-3 of the truth (squared, mean).
    how: "uniform", "proportional" to the last error, or "largest" error first. None if the cap is hit."""
    rng = np.random.default_rng(seed)
    gamma = 1 - 1 / n
    stored = memory(n, rng)
    truth = np.zeros((n, 2))
    truth[:, 1] = gamma ** (n - 1 - np.arange(n))
    q = np.zeros((n, 2))
    priority = np.ones(len(stored))
    for updates in range(cap):
        if ((q - truth) ** 2).mean() <= 1e-3:
            return updates
        if how == "uniform":
            i = rng.integers(len(stored))
        elif how == "proportional":
            p = priority + 1e-3
            i = rng.choice(len(stored), p=p / p.sum())
        else:
            top = np.flatnonzero(priority == priority.max())
            i = top[rng.integers(len(top))]
        s, a = stored[i]
        if a == 0:
            target = 0.0
        elif s == n - 1:
            target = 1.0
        else:
            target = gamma * q[s + 1].max()
        delta = target - q[s, a]
        q[s, a] += alpha * delta
        priority[i] = abs(delta)
    return None


print("updates to learn, median of 10 seeds")
print(" n  stored       uniform  proportional  largest first")
for n in (2, 4, 6, 8, 10):
    sizes = len(memory(n, np.random.default_rng(0)))
    row = []
    for how in ("uniform", "proportional", "largest"):
        runs = [learn(n, how, seed) for seed in range(10)]
        done = [u for u in runs if u is not None]
        row.append(f"{np.median(done):12.0f}" if len(done) == 10 else f"{10 - len(done):2d} hit the cap")
    print(f"{n:2d}  {sizes:6d}  " + "  ".join(row))
print("cap: 200000 updates")
