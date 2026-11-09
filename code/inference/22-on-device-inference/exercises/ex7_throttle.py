"""Exercise 7: an invented throttling curve, not a measured one: full speed for 60 s, then an exponential fall with a
time constant of 120 s to 60 % of it. What a benchmark of 5 s reports against the mean of longer sessions."""
import numpy as np

P0, FLOOR, HOLD, TAU = 20.0, 0.6, 60.0, 120.0  # tokens a second; share kept; seconds at full speed; time constant


def speed(t):
    return np.where(t < HOLD, P0, P0 * (FLOOR + (1 - FLOOR) * np.exp(-(t - HOLD) / TAU)))


t = np.arange(0, 3600, 0.1)
for seconds in (5, 60, 300, 600, 1800):
    mean = speed(t[t < seconds]).mean()
    print(f"first {seconds:5} s: mean {mean:5.2f} tokens a second, {mean / P0:4.0%} of the 5 s figure;"
          f" {mean * seconds:8,.0f} tokens")
