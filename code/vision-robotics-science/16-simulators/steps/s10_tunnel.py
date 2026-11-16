"""Tunnelling: a ball flies at a wall 2 cm thick, with 1 ms steps. The wall is a hard
constraint: when a step ends inside it, the ball is put back on the face it came from and
its speed reversed. A step that jumps the whole wall never ends inside it, so whether the
ball gets through depends on where its steps fall: we try 100 starting points spread over
one step's length."""
import numpy as np

WALL = (1.0, 1.02)


def fly(start, speed, dt=1e-3):
    x, v = start, speed
    for _ in range(int(2.0 / (speed * dt))):
        before, x = x, x + dt * v
        if WALL[0] < x < WALL[1]:
            x, v = (WALL[0], -abs(v)) if before <= WALL[0] else (WALL[1], abs(v))
    return x


def fly_swept(start, speed, dt=1e-3):
    """Continuous collision detection: test the segment the step sweeps, not its end."""
    x, v = start, speed
    for _ in range(int(2.0 / (speed * dt))):
        before, x = x, x + dt * v
        if before <= WALL[0] < x:
            x, v = WALL[0] - (x - WALL[0]), -v
    return x


for speed in (5, 15, 21, 30, 40, 100):
    starts = (np.arange(100) + 0.5) / 100 * speed * 1e-3
    through = np.mean([fly(s, speed) > WALL[1] for s in starts])
    swept = np.mean([fly_swept(s, speed) > WALL[1] for s in starts])
    print(f"{speed:3d} m/s ({speed:3d} mm a step): {through:4.0%} pass through; "
          f"swept test: {swept:.0%}")
