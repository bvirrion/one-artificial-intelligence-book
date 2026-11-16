"""A constant disturbance: the rail tilted by 5 degrees, so gravity pulls the mass back with
m g sin 5 deg. PD stops short of the setpoint; PID adds ki times the integral of the error,
which grows until it cancels the pull. 20 s at 1 ms."""
import numpy as np

SLOPE, G = np.radians(5.0), 9.81


def simulate(controller, seconds=20.0, dt=1e-3, mass=1.0):
    x, v, xs = 0.0, 0.0, []
    for _ in range(int(round(seconds / dt))):
        v += dt * (controller(1.0 - x, v, dt) - mass * G * np.sin(SLOPE)) / mass
        x += dt * v
        xs.append(x)
    return np.array(xs)


class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd, self.integral = kp, ki, kd, 0.0

    def __call__(self, error, v, dt):
        self.integral += dt * error
        return self.kp * error + self.ki * self.integral - self.kd * v


print(f"the slope pulls back with {G * np.sin(SLOPE):.3f} N")
for ki in (0.0, 5.0, 10.0, 20.0):
    xs = simulate(PID(16.0, ki, 8.0))
    error = round((1 - xs[-1]) * 1000, 3) + 0.0
    print(f"ki {ki:4.1f}: overshoot {max(xs.max() - 1, 0) * 100:4.1f} %, error after 20 s "
          f"{error:7.3f} mm")
