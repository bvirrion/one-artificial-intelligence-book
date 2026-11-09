"""Small control tasks in NumPy, taught in Book 4, chapter 7. No download and no renderer.

The interface: reset(seed) -> obs, and step(a) -> (obs, reward, terminated, truncated, info).
"""

import numpy as np

GRAVITY, CART, POLE, HALF_LENGTH, FORCE, DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
X_LIMIT, ANGLE_LIMIT = 2.4, 12 * np.pi / 180


def advance(state, force):
    """One Euler step of the frictionless cart and pole. state has shape (..., 4): x, dx, angle, dangle."""
    x, dx, angle, dangle = state[..., 0], state[..., 1], state[..., 2], state[..., 3]
    cos, sin = np.cos(angle), np.sin(angle)
    total = CART + POLE
    lean = (force + POLE * HALF_LENGTH * dangle**2 * sin) / total
    ddangle = (GRAVITY * sin - cos * lean) / (HALF_LENGTH * (4 / 3 - POLE * cos**2 / total))
    ddx = lean - POLE * HALF_LENGTH * ddangle * cos / total
    return np.stack([x + DT * dx, dx + DT * ddx, angle + DT * dangle, dangle + DT * ddangle], axis=-1)


def fallen(state):
    return (np.abs(state[..., 0]) > X_LIMIT) | (np.abs(state[..., 2]) > ANGLE_LIMIT)


class CartPole:
    """Push left (0) or right (1). Reward 1 per step, including the last one."""

    n_actions, obs_shape = 2, (4,)

    def __init__(self, limit=500):
        self.limit = limit
        self.rng = np.random.default_rng(0)
        self.state, self.t = np.zeros(4), 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state, self.t = self.rng.uniform(-0.05, 0.05, 4), 0
        return self.state.copy()

    def step(self, a):
        self.state = advance(self.state, FORCE if a == 1 else -FORCE)
        self.t += 1
        terminated = bool(fallen(self.state))
        return self.state.copy(), 1.0, terminated, not terminated and self.t >= self.limit, {}


class VecCartPole:
    """n carts at once. A finished cart restarts by itself; its last state is in info["final_obs"]."""

    n_actions, obs_shape = 2, (4,)

    def __init__(self, n, seed, limit=500):
        self.n, self.limit = n, limit
        self.rng = np.random.default_rng(seed)
        self.state, self.t = self.rng.uniform(-0.05, 0.05, (n, 4)), np.zeros(n, int)

    def reset(self):
        self.state, self.t = self.rng.uniform(-0.05, 0.05, (self.n, 4)), np.zeros(self.n, int)
        return self.state.copy()

    def step(self, actions):
        self.state = advance(self.state, np.where(actions == 1, FORCE, -FORCE))
        self.t += 1
        terminated = fallen(self.state)
        truncated = ~terminated & (self.t >= self.limit)
        final = self.state.copy()
        done = terminated | truncated
        self.state[done] = self.rng.uniform(-0.05, 0.05, (int(done.sum()), 4))
        self.t[done] = 0
        return self.state.copy(), np.ones(self.n), terminated, truncated, {"final_obs": final}


class Catch:
    """A ball falls down a binary image of 10 rows and 5 columns. The paddle moves left, stays, or moves right.

    The reward is +1 for a catch and -1 for a miss, on the last step.
    """

    n_actions, rows, cols = 3, 10, 5
    obs_shape = (10, 5)

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.ball, self.height, self.paddle = 0, 0, 2

    def image(self):
        grid = np.zeros((self.rows, self.cols), np.float32)
        grid[self.height, self.ball] = 1.0
        grid[self.rows - 1, self.paddle] = 1.0
        return grid

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ball, self.height, self.paddle = int(self.rng.integers(self.cols)), 0, 2
        return self.image()

    def step(self, a):
        self.paddle = min(max(self.paddle + a - 1, 0), self.cols - 1)
        self.height += 1
        done = self.height == self.rows - 1
        reward = (1.0 if self.paddle == self.ball else -1.0) if done else 0.0
        return self.image(), reward, done, False, {}


# Book 4, chapter 12: bodies with continuous actions.
MAX_SPEED, MAX_TORQUE, PEND_DT, PEND_G = 8.0, 2.0, 0.05, 10.0


def swing(state, torque):
    """One step of a rod of mass 1 and length 1 about its end. state has shape (..., 2): angle (0 is up), speed."""
    angle, speed = state[..., 0], state[..., 1]
    torque = np.clip(torque, -MAX_TORQUE, MAX_TORQUE)
    wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
    reward = -(wrapped**2 + 0.1 * speed**2 + 0.001 * torque**2)
    speed = np.clip(speed + (1.5 * PEND_G * np.sin(angle) + 3.0 * torque) * PEND_DT, -MAX_SPEED, MAX_SPEED)
    return np.stack([angle + speed * PEND_DT, speed], axis=-1), reward


def pendulum_obs(state):
    return np.stack([np.cos(state[..., 0]), np.sin(state[..., 0]), state[..., 1]], axis=-1)


class Pendulum:
    """Torque in [-2, 2] on a rod; observation (cos, sin, speed); 200 steps, never terminated."""

    obs_shape, action_shape, limit = (3,), (1,), 200

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.state, self.t = np.zeros(2), 0

    def reset(self, seed=None, state=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform([-np.pi, -1.0], [np.pi, 1.0]) if state is None else np.array(state, float)
        self.t = 0
        return pendulum_obs(self.state)

    def step(self, a):
        self.state, reward = swing(self.state, float(np.asarray(a).reshape(-1)[0]))
        self.t += 1
        return pendulum_obs(self.state), float(reward), False, self.t >= self.limit, {}


class VecPendulum:
    """n pendulums at once, actions of shape (n, 1). A finished one restarts; its last obs is in info["final_obs"]."""

    obs_shape, action_shape, limit = (3,), (1,), 200

    def __init__(self, n, seed):
        self.n, self.rng = n, np.random.default_rng(seed)
        self.state, self.t = self.start(n), np.zeros(n, int)

    def start(self, k):
        return self.rng.uniform([-np.pi, -1.0], [np.pi, 1.0], (k, 2))

    def reset(self):
        self.state, self.t = self.start(self.n), np.zeros(self.n, int)
        return pendulum_obs(self.state)

    def step(self, actions):
        self.state, reward = swing(self.state, np.asarray(actions).reshape(self.n))
        self.t += 1
        truncated = self.t >= self.limit
        final = pendulum_obs(self.state)
        self.state[truncated] = self.start(int(truncated.sum()))
        self.t[truncated] = 0
        return pendulum_obs(self.state), reward, np.zeros(self.n, bool), truncated, {"final_obs": final}


class Reacher2:
    """A two-link arm, links of length 1, in a plane. Torques in [-1, 1]^2 drive damped joints.

    Observation: cos and sin of both angles, both speeds, the target, and fingertip minus target (10 numbers).
    Reward: minus the distance to the target, minus 0.01 times the squared torque. 50 steps, never terminated.
    """

    obs_shape, action_shape, limit, dt = (10,), (2,), 50, 0.05

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.q, self.dq, self.target, self.t = np.zeros(2), np.zeros(2), np.zeros(2), 0

    def tip(self):
        return np.array([np.cos(self.q[0]) + np.cos(self.q.sum()), np.sin(self.q[0]) + np.sin(self.q.sum())])

    def obs(self):
        return np.concatenate([np.cos(self.q), np.sin(self.q), self.dq / 10, self.target, self.tip() - self.target])

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q, self.dq, self.t = self.rng.uniform(-np.pi, np.pi, 2), np.zeros(2), 0
        radius, bearing = self.rng.uniform(0.3, 1.9), self.rng.uniform(-np.pi, np.pi)
        self.target = radius * np.array([np.cos(bearing), np.sin(bearing)])
        return self.obs()

    def step(self, a):
        u = np.clip(np.asarray(a, float).reshape(2), -1.0, 1.0)
        self.dq = np.clip(self.dq + (10.0 * u - 1.0 * self.dq) * self.dt, -10.0, 10.0)
        self.q = self.q + self.dq * self.dt
        self.t += 1
        reward = -np.linalg.norm(self.tip() - self.target) - 0.01 * float(u @ u)
        return self.obs(), float(reward), False, self.t >= self.limit, {}
