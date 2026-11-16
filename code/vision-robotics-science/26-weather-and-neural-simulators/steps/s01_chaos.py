"""Lorenz-96 with 40 variables: its climate, and two runs from starts a millionth apart."""
import l96
import numpy as np

x = l96.run(l96.attractor(0, 20), 400)
print(f"climate over 20 runs of 20 units: mean {x.mean():.2f}, spread {x.std():.2f}")
a = l96.attractor(1)[0]
b = a + 1e-6 * np.random.default_rng(0).normal(size=l96.N)
gap = np.sqrt(((l96.run(a, 300) - l96.run(b, 300)) ** 2).mean(1))
for day in (0, 5, 10, 15, 20, 25, 30, 40, 60, 75):
    print(f"day {day:2d}: the two runs differ by {gap[4 * day]:.1e}")
grow = np.polyfit(np.arange(40, 161), np.log(gap[40:161]), 1)[0]   # days 10 to 40
print(f"error doubling time: {np.log(2) / grow / 4:.1f} days")
