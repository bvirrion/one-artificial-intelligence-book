"""A new file: a point mass of 1 kg on a frictionless rail, pushed towards a setpoint 1 m
away by a force proportional to the error, u = kp (r - x); 10 s at 1 ms, semi-implicit
Euler."""
import numpy as np


def simulate(force, seconds=10.0, dt=1e-3, mass=1.0):
    x, v, xs = 0.0, 0.0, []
    for k in range(int(round(seconds / dt))):
        v += dt * force(x, v, k * dt) / mass
        x += dt * v
        xs.append(x)
    return np.array(xs)


for kp in (1.0, 4.0, 16.0):
    xs = simulate(lambda x, v, t, kp=kp: kp * (1.0 - x))
    low, high = xs[-1000:].min() + 0.0, xs[-1000:].max()
    print(f"kp {kp:4.1f} N/m: peak {xs.max():.3f} m, overshoot {(xs.max() - 1) * 100:.0f} %, "
          f"last second between {abs(low):5.3f} and {high:.3f} m")
