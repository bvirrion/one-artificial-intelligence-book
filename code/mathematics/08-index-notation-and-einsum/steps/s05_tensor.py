"""Three axes with three meanings: batch, time, dim."""
import numpy as np

# 2 sentences, 3 tokens each, 4 numbers per token. Each entry spells out where it sits.
x = np.array([[[100 * b + 10 * t + d for d in range(4)] for t in range(3)] for b in range(2)], dtype=float)
print("x.shape (batch, time, dim):", x.shape)
print("sentence 1, token 2:", x[1, 2])
print("every first number, by sentence and token:\n", x[:, :, 0])
print("mean over time 'btd->bd', sentence 0:", np.einsum("btd->bd", x)[0] / 3)
print("same, by axis:", x.mean(axis=1)[0])
