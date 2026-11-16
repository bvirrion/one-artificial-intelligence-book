"""A motor limit: the force is clipped to 1 N on the 5-degree slope, of which gravity takes
0.855. The integral keeps growing while the motor is saturated (windup), and the mass
overshoots; clamping, which stops integrating while the output is saturated and the error
pushes the same way, fixes it. 30 s at 1 ms."""
import numpy as np

SLOPE, G, LIMIT = np.radians(5.0), 9.81, 1.0


class PID:
    def __init__(self, kp, ki, kd, clamp):
        self.kp, self.ki, self.kd, self.clamp, self.integral = kp, ki, kd, clamp, 0.0

    def __call__(self, error, v, dt):
        u = self.kp * error + self.ki * self.integral - self.kd * v
        if not (self.clamp and abs(u) >= LIMIT and np.sign(u) == np.sign(error)):
            self.integral += dt * error
        return float(np.clip(u, -LIMIT, LIMIT))


for clamp in (False, True):
    pid, x, v, xs, top = PID(16.0, 10.0, 8.0, clamp), 0.0, 0.0, [], 0.0
    for _ in range(30000):
        v += 1e-3 * (pid(1.0 - x, v, 1e-3) - G * np.sin(SLOPE))
        x += 1e-3 * v
        xs.append(x)
        top = max(top, pid.ki * pid.integral)
    outside = np.nonzero(np.abs(np.array(xs) - 1.0) > 0.02)[0]
    print(f"{'clamped' if clamp else 'plain':>7}: peak {max(xs):.3f} m, overshoot "
          f"{(max(xs) - 1) * 100:5.1f} %, settles in {(outside.max() + 1) / 1000:5.2f} s, "
          f"integral up to {top:.2f} N")
