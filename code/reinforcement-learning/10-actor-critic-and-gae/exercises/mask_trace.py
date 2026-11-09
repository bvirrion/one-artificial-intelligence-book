"""Exercise 6: one cart whose episode falls at step 2 of a 5-step window. Targets with the mask right and shifted."""
import numpy as np

GAMMA = 0.99
rewards = np.ones((5, 1))
next_values = np.array([[80.0], [70.0], [90.0], [95.0], [94.0]])  # V of the true next state
terminated = np.array([[0], [0], [1], [0], [0]])
ends = terminated.astype(bool)
for name, shift in (("right", 0), ("shifted", 1)):
    g = np.zeros_like(rewards)
    for t in range(4, -1, -1):
        ahead = next_values[t] if t == 4 else np.where(ends[t], next_values[t], g[t + 1])
        g[t] = rewards[t] + GAMMA * (1 - terminated[t - shift]) * ahead
    print(f"{name:8s}" + " ".join(f"{x:7.2f}" for x in g[:, 0]))
