"""Total probability and the chain rule, as sampling in stages."""
import numpy as np

rng = np.random.default_rng(11)
n = 1_000_000
BAGS = np.array([0.5, 0.3, 0.2])
RED = np.array([0.9, 0.5, 0.1])
bag = rng.choice(3, size=n, p=BAGS)
red = rng.random(n) < RED[bag]
print("P(red), simulated:", round(red.mean(), 4))
print("sum of P(bag) P(red | bag):", round(float(BAGS @ RED), 4))
for b in range(3):
    print(f"bag {b}: P(bag and red) simulated {(red & (bag == b)).mean():.4f}, chain rule {BAGS[b] * RED[b]:.4f}")
second = rng.random(n) < RED[bag]
print("P(red, then red), simulated:", round((red & second).mean(), 4))
print("sum of P(bag) P(red | bag)^2:", round(float(BAGS @ RED ** 2), 4))
print("P(red)^2, which assumes no shared bag:", round(float((BAGS @ RED) ** 2), 4))
