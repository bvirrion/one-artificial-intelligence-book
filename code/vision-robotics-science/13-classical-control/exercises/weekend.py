"""Weekend problem: a camera gimbal's pitch axis, J theta'' = tau + wind, J = 0.02 kg m^2,
theta the camera's tilt from the horizon. Every part of the problem, at 1 ms steps."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from controlkit import dlqr  # noqa: E402

J, DT = 0.02, 1e-3
KP = J * 10.0**2                                      # natural frequency 10 rad/s
RULE = 2 * np.sqrt(KP * J)


def run(kp, kd, ki=0.0, start=10.0, wind=0.0, limit=np.inf, clamp=False, seconds=5.0):
    th, w, integral, ths = np.radians(start), 0.0, 0.0, []
    for _ in range(int(round(seconds / DT))):
        u = -kp * th - kd * w - ki * integral
        if not (clamp and abs(u) >= limit and np.sign(u) == np.sign(-th)):
            integral += DT * th
        w += DT * (float(np.clip(u, -limit, limit)) + wind) / J
        th += DT * w
        ths.append(th)
    ths = np.degrees(np.array(ths))
    outside = np.nonzero(np.abs(ths) > 0.02 * abs(start))[0] if start else []
    return ths, (outside.max() + 1) * DT if len(outside) else 0.0


print(f"part 1: kp {KP:.2f} N m/rad, the damping rule gives kd {RULE:.3f} N m s/rad")
for zeta in (0.5, 0.7, 1.0, 1.5):
    ths, settle = run(KP, zeta * RULE)
    print(f"  zeta {zeta:.1f}: from 10 deg, past the horizon by {max(-ths.min(), 0):.2f} deg, "
          f"within 2 % after {settle:.3f} s")
print("part 2: a steady wind of 0.05 N m")
for ki in (0.0, 5.0):
    ths, _ = run(KP, RULE, ki, start=0.0, wind=0.05)
    print(f"  ki {ki:.1f}: tilt after 5 s {ths[-1]:+.3f} deg (PD alone predicts "
          f"{np.degrees(0.05 / KP):.3f})")
A, B = np.array([[1.0, DT], [0.0, 1.0]]), np.array([[0.0], [DT / J]])
K, _, iterations = dlqr(A, B, np.diag([100.0, 1.0]), np.array([[1.0]]))
lam = np.log(np.linalg.eigvals(A - B @ K).astype(complex)) / DT
wn = np.sqrt(np.prod(lam).real)
print(f"part 3: LQR, Q = diag(100, 1), R = 1: {iterations} iterations, K = {K.round(3).ravel().tolist()}")
print(f"  closed loop: natural frequency {wn:.2f} rad/s, damping ratio {-lam.sum().real / (2 * wn):.3f}")
print("part 4: a 30 deg knock in the wind, motor limit 0.15 N m, PID ki 5")
for clamp in (False, True):
    ths, settle = run(KP, RULE, 5.0, start=30.0, wind=0.05, limit=0.15, clamp=clamp)
    print(f"  {'clamped' if clamp else 'plain':>7}: past the horizon by {max(-ths.min(), 0):.2f} deg, "
          f"within 2 % after {settle:.3f} s")
print("part 5: around the damping rule")
for ratio in (0.9, 0.95, 1.0, 1.05, 1.1):
    ths, settle = run(KP, ratio * RULE)
    poles = np.roots([J, ratio * RULE, KP])
    print(f"  kd = {ratio:.2f} x rule: past the horizon by {max(-ths.min(), 0):.1e} deg, "
          f"settles in {settle:.3f} s, poles {np.sort_complex(poles).round(2)}")
