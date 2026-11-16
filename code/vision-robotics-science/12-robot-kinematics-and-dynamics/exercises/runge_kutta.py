"""Exercise 6: a classical fourth-order Runge-Kutta step, written here, against
semi-implicit Euler on s10's two releases, 10 s at 10 ms and at 1 ms. Energy change at the
end and the worst on the way, and the number of times each method evaluates the dynamics."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))
zero = np.zeros(2)


def rk4(q, qd, dt):
    def f(state):
        return np.concatenate([state[2:], arm.accel(state[:2], state[2:], zero)])
    s = np.concatenate([q, qd])
    k1 = f(s)
    k2 = f(s + dt / 2 * k1)
    k3 = f(s + dt / 2 * k2)
    k4 = f(s + dt * k3)
    s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[:2], s[2:]


for name, q0 in (("gentle swing", [-1.2, 0.2]), ("violent tumble", [1.0, 0.5])):
    for dt in (1e-2, 1e-3):
        row = []
        for method in ("semi-implicit", "rk4"):
            q, qd = np.array(q0), zero.copy()
            e0, worst = arm.energy(q, qd), 0.0
            for _ in range(int(round(10 / dt))):
                q, qd = rk4(q, qd, dt) if method == "rk4" else arm.step(q, qd, zero, dt)
                worst = max(worst, abs(arm.energy(q, qd) - e0))
            row.append(f"{method} {arm.energy(q, qd) - e0:+.1e} J (worst {worst:.1e})")
        print(f"{name}, {dt * 1000:.0f} ms: " + "; ".join(row))
print("evaluations of the dynamics per step: semi-implicit 1, rk4 4")
