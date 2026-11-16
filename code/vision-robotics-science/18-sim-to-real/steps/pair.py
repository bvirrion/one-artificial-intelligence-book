"""Ch. 18's simulator pair. 'sim' is the pendulum of lab/rl_control.py, integrated in five
substeps of 10 ms per 50 ms decision; 'real' is the same code with a heavier rod, a damped
joint that sticks, a delay on the torque and noise on it. Both are simulators: the 'real' one
only plays the part of the robot, and its parameters are hidden in robot.py.

    Params(mass, viscous, coulomb, delay, noise)    sim() -> Params()
    Pendulums(params, seeds) -> n pendulums at once: .obs()  .step(torque)  .upright()
    run(policy, params, seeds) -> fraction of starts held upright over the last 2.5 s
"""

from typing import NamedTuple

import numpy as np
from lab.rl_control import MAX_SPEED, MAX_TORQUE, PEND_DT, PEND_G

# substeps a decision; decisions an episode; the last ones held; radians from upright
SUB, STEPS, HOLD, UPRIGHT = 5, 200, 50, 0.2


class Params(NamedTuple):
    mass: float = 1.0  # the rod's mass (kg); the torque's effect scales as 1 / mass
    viscous: float = 0.0  # joint damping, N m s / rad
    coulomb: float = 0.0  # joint friction torque, N m: the joint sticks below it
    delay: float = 0.0  # seconds between a command and its torque
    noise: float = 0.0  # standard deviation of the torque noise, N m


def sim():
    return Params()


class Pendulums:
    """n rods about their ends (angle 0 is up), each with its own parameters if `params` is a
    list. Torques are clipped to MAX_TORQUE, delayed by whole substeps, and noised."""

    def __init__(self, params, seeds):
        self.n = len(seeds)
        ps = params if isinstance(params, list) else [params] * self.n
        self.p = {k: np.array([getattr(p, k) for p in ps]) for k in Params._fields}
        self.lag = np.round(self.p["delay"] / (PEND_DT / SUB)).astype(int)
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.state = np.array([r.uniform([-np.pi, -1.0], [np.pi, 1.0]) for r in self.rngs])
        self.queue = np.zeros((self.n, int(self.lag.max()) + 1))
        self.t = 0

    def obs(self):
        a, w = self.state[:, 0], self.state[:, 1]
        return np.stack([np.cos(a), np.sin(a), w], -1).astype(np.float32)

    def step(self, torque):
        h = PEND_DT / SUB
        cmd = np.clip(np.asarray(torque, float).reshape(self.n), -MAX_TORQUE, MAX_TORQUE)
        noise = np.array([r.normal() for r in self.rngs]) * self.p["noise"]
        for _ in range(SUB):
            self.queue = np.roll(self.queue, 1, 1)
            self.queue[:, 0] = cmd + noise
            tau = self.queue[np.arange(self.n), self.lag]
            a, w = self.state[:, 0], self.state[:, 1]
            torque_term = 3.0 * (tau - self.p["viscous"] * w) / self.p["mass"]
            drive = 1.5 * PEND_G * np.sin(a) + torque_term
            grip = 3.0 * self.p["coulomb"] / self.p["mass"]  # friction, as acceleration
            free = w + h * drive
            stuck = np.abs(free) <= h * grip  # friction can stop it
            w = np.where(stuck, 0.0, free - h * grip * np.sign(free))
            w = np.clip(w, -MAX_SPEED, MAX_SPEED)
            self.state = np.stack([a + h * w, w], -1)
        self.t += 1
        return self.obs()

    def upright(self):
        return np.abs((self.state[:, 0] + np.pi) % (2 * np.pi) - np.pi) < UPRIGHT


def run(policy, params, seeds):
    """policy(obs (n, 3)) -> torques (n,). The fraction of starts upright at every one of the
    last HOLD decisions of STEPS."""
    env, held = Pendulums(params, list(seeds)), np.ones(len(seeds), bool)
    for k in range(STEPS):
        env.step(policy(env.obs()))
        if k >= STEPS - HOLD:
            held &= env.upright()
    return held.mean()
