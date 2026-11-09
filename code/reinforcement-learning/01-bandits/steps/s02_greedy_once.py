import numpy as np

rng = np.random.default_rng(0)
means = rng.uniform(0.0, 1.0, size=10)
print("win probabilities:", np.round(means, 2))
print("best arm:", means.argmax())

arm = 3
reward = float(rng.random() < means[arm])
print(f"pulled arm {arm}, reward {reward}")

totals, counts = np.zeros(10), np.zeros(10)
for _ in range(1000):
    estimates = totals / np.maximum(counts, 1)
    arm = estimates.argmax()
    reward = float(rng.random() < means[arm])
    totals[arm] += reward
    counts[arm] += 1
print("pulls per arm:", counts.astype(int))
print("reward per pull:", totals.sum() / 1000)
