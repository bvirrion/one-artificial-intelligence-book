"""Fit a seasonal curve with a gradient derived by hand."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


print("generated: 720 months, a trend, a yearly cycle and noise")
print("first:", t[0], round(y[0], 2), " last:", round(t[-1], 3), round(y[-1], 2))
print("smallest:", round(y.min(), 2), " largest:", round(y.max(), 2))
print("twelve months:", y[300:312].round(1))
