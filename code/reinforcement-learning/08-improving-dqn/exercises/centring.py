"""Shift V up by c and A down by c: Q doesn't move, so the loss can't tell. Centring removes the freedom."""
import numpy as np

rng = np.random.default_rng(0)
v, a = rng.normal(size=3), rng.normal(size=(3, 4))
for c in (0.0, 1.0, -5.0):
    q_free = (v + c)[:, None] + (a - c)
    q_mean = (v + c)[:, None] + (a - c) - (a - c).mean(axis=1, keepdims=True)
    print(f"c = {c:5.1f}: uncentred Q {np.round(q_free[0], 4)}, mean-centred Q {np.round(q_mean[0], 4)}")
q_max = v[:, None] + a - a.max(axis=1, keepdims=True)
q_mean = v[:, None] + a - a.mean(axis=1, keepdims=True)
print("greedy actions, max-centred:", q_max.argmax(axis=1), " mean-centred:", q_mean.argmax(axis=1))
print(f"V under mean centring is the mean of Q over actions: {np.allclose(q_mean.mean(axis=1), v)}")
