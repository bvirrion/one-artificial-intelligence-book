import numpy as np

N, GAMMA, EPSILON, ALPHA = 6, 0.9, 0.3, 0.2


def episode(q, rng):
    """Epsilon-greedy along a row of N cells. Action 1 moves right; action 0 ends with nothing.
    Right from the last cell pays 1 and ends."""
    s, path = 0, []
    while True:
        a = int(rng.integers(2)) if rng.random() < EPSILON else int((q[s] + 1e-9 * rng.random(2)).argmax())
        r = 1.0 if (a == 1 and s == N - 1) else 0.0
        path.append((s, a, r))
        if a == 0 or s == N - 1:
            return path
        s += 1


def learn(n, seed, episodes=500, checks=(50, 100, 500)):
    """n-step Q-learning targets with no correction for the exploring moves inside the n steps."""
    rng = np.random.default_rng(seed)
    q = np.zeros((N, 2))
    seen = []
    for e in range(1, episodes + 1):
        path = episode(q, rng)
        for t, (s, a, _) in enumerate(path):
            ahead = path[t:t + n]
            g = sum(GAMMA**k * r for k, (_, _, r) in enumerate(ahead))
            if t + n < len(path):
                g += GAMMA**n * q[path[t + n][0]].max()
            q[s, a] += ALPHA * (g - q[s, a])
        if e in checks:
            seen.append(q[0, 1])
    return seen


print(f"Q(start, right) after 50, 100 and 500 episodes, median of 100 runs; the truth is {GAMMA ** (N - 1):.3f}")
for n in (1, 3, 10):
    rows = np.median([learn(n, seed) for seed in range(100)], axis=0)
    print(f"n = {n:2d}: " + "  ".join(f"{x:.3f}" for x in rows))
