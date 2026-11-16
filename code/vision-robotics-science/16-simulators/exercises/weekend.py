"""Weekend problem: choosing a time step for a pick-and-place simulator. A 0.2 kg part held
by fingers whose contact is a penalty spring of 100,000 N/m with a 20 N s/m damper, a
squeeze of 20 N, a part whose thinnest wall is 5 mm, and a hand that moves at up to 2 m/s.
Each part's hand answer checked by simulation; the last part timed on this laptop."""
import time

import numpy as np
from lab.arm_contact import PushScene, reach_torque

M, K, C, SQUEEZE, WALL, SPEED, G = 0.2, 1e5, 20.0, 20.0, 0.005, 2.0, 9.81

# 1. The stable step: the spectral radius of semi-implicit Euler's one-step matrix.
def radius(h, c):
    a = np.array([[1 - h * c / M, -h * K / M], [h * (1 - h * c / M), 1 - h * h * K / M]])
    return np.abs(np.linalg.eigvals(a)).max()


for c in (0.0, C):
    steps = np.arange(1e-6, 4e-3, 1e-6)
    print(f"1. c = {c:4.1f}: stable up to "
          f"{steps[[radius(h, c) <= 1 + 1e-12 for h in steps]].max() * 1000:.3f} ms")

# 2. The penetration under the squeeze plus the part's weight, settled at 0.1 ms steps.
y, v = 0.0, 0.0
for _ in range(20000):
    force = -SQUEEZE - M * G + (max(0.0, -K * y - C * v) if y < 0 else 0.0)
    v += 1e-4 * force / M
    y += 1e-4 * v
print(f"2. settled depth {-y * 1000:.4f} mm")


# 3. Tunnelling: a point crossing the 5 mm wall, 200 starting phases over one step.
def through(speed, dt):
    passed = 0
    for start in (np.arange(200) + 0.5) / 200 * speed * dt:
        x = start - 0.1
        while x < 0.1:
            x += speed * dt
            if 0.0 < x < WALL:
                break
        passed += x >= WALL
    return passed / 200


for dt in (1e-3, 2.5e-3, 2.6e-3):
    print(f"3. step {dt * 1000:.1f} ms: at {SPEED} m/s, {through(SPEED, dt):.0%} pass through; "
          f"bound {WALL / dt:.2f} m/s")

# 4. Cost: laptop seconds per simulated second of the arm-and-block scene of chapter 16.
for substeps in (10, 40):
    scene = PushScene(substeps=substeps)
    tau = reach_torque(scene.arm, scene.q, scene.qd, (0.8, scene.table_y + 0.05))
    start = time.perf_counter()
    for _ in range(100):
        scene.step(tau)
    cost = (time.perf_counter() - start) / (100 * scene.dt)
    print(f"4. physics step {scene.physics_dt * 1000:.2f} ms: {cost:.3f} s per simulated second")
