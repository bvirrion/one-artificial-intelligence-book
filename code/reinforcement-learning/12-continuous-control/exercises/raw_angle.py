"""Exercise 4: DDPG (s03) fed the raw angle, wrapped to [-pi, pi), and the speed, instead of cos, sin and speed."""
import numpy as np
from _load import load
from lab.rl_control import MAX_TORQUE, Pendulum


class RawPendulum(Pendulum):
    obs_shape = (2,)

    def reset(self, seed=None, state=None):
        super().reset(seed, state)
        return self.raw()

    def step(self, a):
        _, reward, terminated, truncated, info = super().step(a)
        return self.raw(), reward, terminated, truncated, info

    def raw(self):
        return np.array([(self.state[0] + np.pi) % (2 * np.pi) - np.pi, self.state[1]])


names = load("s03_ddpg.py")
for name, env, dim in (("cos, sin, speed", Pendulum, 3), ("raw angle, speed", RawPendulum, 2)):
    scores = [names["train"](names["DDPG"](dim, 1, seed), env, MAX_TORQUE, seed, 8_000)[-1][1] for seed in range(3)]
    print(f"{name:17s}: " + " ".join(f"{s:7.1f}" for s in scores))
