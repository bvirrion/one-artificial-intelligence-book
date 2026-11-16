"""Exercise 8: tune the PID of s11 for a range of worlds instead of one. Twelve worlds with
friction drawn from 0.25 to 0.40 and a delay of 0, 10, 20 or 30 ms; for each set of gains on
a grid, the share of worlds where the block is within 2 mm of the target at 6 s and stays
there for the last second, and the settling time in the nominal simulator."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_drop import G  # noqa: E402

LIMIT, TARGET = 5.0, 0.5


def run(gains, mu=0.3, delay=0.0, dt=1e-3, control=1e-2, seconds=6.0):
    kp, ki, kd = gains
    x, v, integral, force = 0.0, 0.0, 0.0, 0.0
    queue, every, xs = [0.0] * int(round(delay / dt)), int(round(control / dt)), []
    for i in range(int(round(seconds / dt))):
        if i % every == 0:
            error = TARGET - x
            if abs(kp * error + ki * (integral + control * error) - kd * v) < LIMIT:
                integral += control * error
            force = min(LIMIT, max(-LIMIT, kp * error + ki * integral - kd * v))
        queue.append(force)
        free = v + dt * queue.pop(0)
        stop = mu * G * dt
        v = free + min(stop, max(-stop, -free))
        x += dt * v
        xs.append(x)
    return np.array(xs)


def held(xs):
    return bool(np.all(np.abs(xs[-1000:] - TARGET) <= 0.002))


def settle(xs):
    outside = np.nonzero(np.abs(xs - TARGET) > 0.002)[0]
    return (outside[-1] + 1) * 1e-3 if len(outside) else 0.0


rng = np.random.default_rng(0)
worlds = [(rng.uniform(0.25, 0.40), rng.choice([0.0, 0.01, 0.02, 0.03])) for _ in range(12)]
results = []
for gains in itertools.product((40, 80, 160, 320), (25, 50, 100, 200), (8, 16, 32)):
    share = np.mean([held(run(gains, mu, delay)) for mu, delay in worlds])
    results.append((share, -settle(run(gains)), gains))
nominal = next(r for r in results if r[2] == (160, 50, 16))
print(f"s11's gains (160, 50, 16): {nominal[0]:.0%} of worlds held, "
      f"settles in {-nominal[1]:.2f} s in the simulator")
for share, minus_t, gains in sorted(results, reverse=True)[:3]:
    print(f"gains {gains}: {share:.0%} of worlds held, settles in {-minus_t:.2f} s in the simulator")
