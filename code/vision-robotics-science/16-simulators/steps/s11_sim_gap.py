"""The gap between the simulator and the world. A 1 kg block on a table is pushed by an
actuator that gives at most 5 N, under a PID controller (chapter 13) tuned in this
simulator to bring it to 0.5 m and hold it within 2 mm. Then the same controller meets a
world the simulator got slightly wrong: friction 20 % higher, a 20 ms delay between the
command and the force, or both."""
import numpy as np
from s01_drop import G
from s04_friction import MU

KP, KI, KD, LIMIT, TARGET = 160.0, 50.0, 16.0, 5.0, 0.5


def run(mu=MU, delay=0.0, dt=1e-3, control=1e-2, seconds=6.0):
    x, v, integral, force = 0.0, 0.0, 0.0, 0.0
    queue, every, xs = [0.0] * int(round(delay / dt)), int(round(control / dt)), []
    for i in range(int(round(seconds / dt))):
        if i % every == 0:                                 # the controller runs at 100 Hz
            error = TARGET - x
            if abs(KP * error + KI * (integral + control * error) - KD * v) < LIMIT:
                integral += control * error                # no wind-up while saturated
            force = float(np.clip(KP * error + KI * integral - KD * v, -LIMIT, LIMIT))
        queue.append(force)
        free = v + dt * queue.pop(0)
        v = free + np.clip(-free, -mu * G * dt, mu * G * dt)   # friction impulse, 1 kg
        x += dt * v
        xs.append(x)
    return np.array(xs)


def settled(xs, dt=1e-3, tol=0.002):
    """The time after which the block stays within tol of the target; None if it ends
    outside."""
    outside = np.nonzero(np.abs(xs - TARGET) > tol)[0]
    if len(outside) and outside[-1] == len(xs) - 1:
        return None
    return (outside[-1] + 1) * dt if len(outside) else 0.0


for name, mu, delay in (("the simulator", MU, 0.0), ("friction 0.36", 0.36, 0.0),
                        ("delay 20 ms", MU, 0.02), ("both", 0.36, 0.02)):
    xs = run(mu, delay)
    when = settled(xs)
    end = "still outside 2 mm at 6 s" if when is None else f"within 2 mm after {when:.2f} s"
    print(f"{name:13s}: ends {(xs[-1] - TARGET) * 1000:+5.1f} mm off, overshoot "
          f"{max(0.0, xs.max() - TARGET) * 1000:4.1f} mm, {end}")
