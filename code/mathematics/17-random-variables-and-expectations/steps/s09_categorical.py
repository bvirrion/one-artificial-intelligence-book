"""A categorical: rng.choice with p; sampling against taking the most likely."""
import numpy as np

rng = np.random.default_rng(7)
p = np.array([0.6, 0.3, 0.1])
drawn = rng.choice(3, size=1_000_000, p=p)
print("frequencies:", (np.bincount(drawn) / drawn.size).round(4))
print("always the most likely, then 10 picks:", np.full(10, p.argmax()).tolist())
print("sampled, 10 picks:                    ", rng.choice(3, size=10, p=p).tolist())
print("always the most likely: right with probability", p.max())
print("a random sample: right with probability", round(float(p @ p), 2))
