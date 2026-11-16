"""PD control: add a force against the velocity, u = kp (r - x) - kd v. With kp = 16 N/m,
three derivative gains; overshoot, and the settling time, after which the mass stays within
2 % of the step."""
import numpy as np


def simulate(force, seconds=10.0, dt=1e-3, mass=1.0):
    x, v, xs = 0.0, 0.0, []
    for k in range(int(round(seconds / dt))):
        v += dt * force(x, v, k * dt) / mass
        x += dt * v
        xs.append(x)
    return np.array(xs)


def settling(xs, dt=1e-3, band=0.02):
    outside = np.nonzero(np.abs(xs - 1.0) > band)[0]
    return (outside.max() + 1) * dt if len(outside) else 0.0


for kd in (2.0, 8.0, 20.0):
    xs = simulate(lambda x, v, t, kd=kd: 16.0 * (1.0 - x) - kd * v)
    print(f"kd {kd:4.1f} N s/m: overshoot {max(xs.max() - 1, 0) * 100:4.1f} %, "
          f"settles in {settling(xs):.2f} s")
