import numpy as np

rng = np.random.default_rng(0)
means = rng.uniform(0.0, 1.0, size=10)
print("win probabilities:", np.round(means, 2))
print("best arm:", means.argmax())

arm = 3
reward = float(rng.random() < means[arm])
print(f"pulled arm {arm}, reward {reward}")
