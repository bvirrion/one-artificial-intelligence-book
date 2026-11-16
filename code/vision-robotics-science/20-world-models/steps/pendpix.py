"""Chapter 20's pictures: Book 4's pendulum (lab/rl_control.py) drawn from above its pivot as
a 32 x 32 grey picture, a rod from the centre with a disc at its tip, angle 0 up.

    picture(angle) -> (32, 32) float32 in [0, 1];  pictures(angles) -> (n, 32, 32)
    record(n=200, steps=100, seed=0, distract=False) -> dict: pictures (n, steps + 1, 32, 32),
        torques (n, steps), rewards (n, steps), states (n, steps + 1, 2); random torques
"""
import numpy as np
from lab.rl_control import MAX_TORQUE, swing

SIZE, LENGTH, WIDTH, TIP = 32, 12.0, 1.2, 2.2      # pixels
_ys, _xs = np.mgrid[0:SIZE, 0:SIZE] + 0.5


def pictures(angles):
    """The rod at each angle: brightness falls off over a pixel from its edge."""
    a = np.asarray(angles, float)[:, None, None]
    c = SIZE / 2
    tx, ty = c + LENGTH * np.sin(a), c - LENGTH * np.cos(a)     # the tip; 0 is up
    t = np.clip(((_xs - c) * (tx - c) + (_ys - c) * (ty - c)) / LENGTH**2, 0, 1)
    rod = np.hypot(_xs - c - t * (tx - c), _ys - c - t * (ty - c)) - WIDTH / 2
    tip = np.hypot(_xs - tx, _ys - ty) - TIP
    return np.clip(1 - np.minimum(rod, tip), 0, 1).astype(np.float32)


def picture(angle):
    return pictures([angle])[0]


def squares(n, steps, rng, k=3):
    """k grey squares of 6 x 6 pixels per episode, each drifting at its own speed and
    wrapping round the edges: (n, steps + 1, 32, 32)."""
    start = rng.uniform(0, SIZE, (n, 1, k, 2))
    speed = rng.uniform(-1.5, 1.5, (n, 1, k, 2))
    where = (start + speed * np.arange(steps + 1)[None, :, None, None]) % SIZE
    out = np.zeros((n, steps + 1, SIZE, SIZE), np.float32)
    for j in range(k):
        x, y = where[:, :, j, 0][..., None, None], where[:, :, j, 1][..., None, None]
        dx = (_xs - x + SIZE / 2) % SIZE - SIZE / 2
        dy = (_ys - y + SIZE / 2) % SIZE - SIZE / 2
        out = np.maximum(out, 0.5 * ((np.abs(dx) < 3) & (np.abs(dy) < 3)))
    return out


def record(n=200, steps=100, seed=0, hold=5, distract=False):
    """n episodes from random starts; each torque uniform in [-2, 2], held for `hold` steps;
    with `distract`, grey squares drifting behind the rod."""
    rng = np.random.default_rng(seed)
    state = rng.uniform([-np.pi, -1.0], [np.pi, 1.0], (n, 2))
    torques = np.repeat(rng.uniform(-MAX_TORQUE, MAX_TORQUE, (n, steps // hold)), hold, 1)
    states, rewards = [state], []
    for t in range(steps):
        state, reward = swing(state, torques[:, t])
        states.append(state)
        rewards.append(reward)
    states = np.stack(states, 1)
    pics = pictures(states[..., 0].ravel()).reshape(n, steps + 1, SIZE, SIZE)
    if distract:
        pics = np.maximum(pics, squares(n, steps, rng)).astype(np.float32)
    return {"pictures": pics, "torques": torques.astype(np.float32),
            "rewards": np.stack(rewards, 1).astype(np.float32),
            "states": states.astype(np.float32)}
