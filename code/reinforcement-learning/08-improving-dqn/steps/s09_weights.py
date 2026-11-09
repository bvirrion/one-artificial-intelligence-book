import numpy as np

SIZE, UPDATES = 1000, 20000


def estimate(seed, alpha, beta, lr=0.02):
    """Learn the mean of stored rewards (10 with chance 0.1, else 0) by replay, prioritised by |error|."""
    rng = np.random.default_rng(seed)
    rewards = np.where(rng.random(SIZE) < 0.1, 10.0, 0.0)
    v, priority = 0.0, np.ones(SIZE)
    for _ in range(UPDATES):
        p = priority**alpha
        p /= p.sum()
        i = rng.choice(SIZE, p=p)
        weight = (SIZE * p[i]) ** -beta / (SIZE * p.min()) ** -beta
        delta = rewards[i] - v
        v += lr * weight * delta
        priority[i] = abs(delta) + 0.01
    return v, rewards.mean()


print("the true value is the mean of the 1000 stored rewards; 20 seeds, median")
for alpha, beta in ((0.0, 0.0), (0.6, 0.0), (0.6, 1.0), (1.0, 0.0), (1.0, 1.0)):
    rows = np.array([estimate(seed, alpha, beta) for seed in range(20)])
    print(f"priority power {alpha}, weight power {beta}: estimate {np.median(rows[:, 0]):.3f},"
          f" stored mean {np.median(rows[:, 1]):.3f}, error {np.median(rows[:, 0] - rows[:, 1]):+.3f}")
