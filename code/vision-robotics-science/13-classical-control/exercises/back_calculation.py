"""Exercise 4: anti-windup by back-calculation on s04's rail: the integrator is fed
ki e + kaw (u_sat - u), so that it unwinds while the motor is saturated. Overshoot and
settling time for three gains kaw, against the plain and clamped integrators of s04."""
import numpy as np

SLOPE, G, LIMIT, KP, KI, KD = np.radians(5.0), 9.81, 1.0, 16.0, 10.0, 8.0


def run(kaw=None, clamp=False):
    x, v, integral, xs = 0.0, 0.0, 0.0, []
    for _ in range(30000):
        e = 1.0 - x
        u = KP * e + integral - KD * v
        sat = float(np.clip(u, -LIMIT, LIMIT))
        if kaw is not None:
            integral += 1e-3 * (KI * e + kaw * (sat - u))
        elif not (clamp and abs(u) >= LIMIT and np.sign(u) == np.sign(e)):
            integral += 1e-3 * KI * e
        v += 1e-3 * (sat - G * np.sin(SLOPE))
        x += 1e-3 * v
        xs.append(x)
    xs = np.array(xs)
    outside = np.nonzero(np.abs(xs - 1.0) > 0.02)[0]
    return (xs.max() - 1) * 100, (outside.max() + 1) / 1000


for name, kw in (("plain", {}), ("clamped", {"clamp": True}), ("kaw 1", {"kaw": 1.0}),
                 ("kaw 5", {"kaw": 5.0}), ("kaw 20", {"kaw": 20.0})):
    over, settle = run(**kw)
    print(f"{name:>7}: overshoot {over:5.1f} %, settles in {settle:5.2f} s")
