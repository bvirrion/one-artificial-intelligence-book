import numpy as np
import torch
from torch import nn

DT, SPEED, HALF_WIDTH = 0.1, 1.0, 1.0  # a step of 0.1 s at 1 m/s on a road 2 m wide
ROCK = 300  # a rock in the middle of the road, 0.6 m wide, met on steps 291 to 309


class Track:
    """A car on a winding road. It sees its offset from the centre line, its heading relative to the road,
    and the road's curvature where it is; it chooses a turn rate in [-1, 1]. A gust turns it a little at
    random each step. Reward 1 per step on the road; leaving the road ends the episode."""

    def __init__(self, length=600, gust=0.002):
        self.length, self.gust = length, gust

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.bends = self.rng.uniform(-0.4, 0.4, self.length // 50 + 2)  # curvature every 50 steps
        self.t, self.offset, self.heading = 0, self.rng.uniform(-0.02, 0.02), 0.0
        return self.obs()

    def curvature(self):
        k = self.t / 50
        i, f = int(k), k - int(k)
        return (1 - f) * self.bends[i] + f * self.bends[i + 1]

    def obs(self):  # and how far ahead the rock is, in hundreds of steps, from 1 down to -1
        return np.array([self.offset, self.heading, self.curvature(), np.clip((ROCK - self.t) / 100, -1, 1)])

    def step(self, turn):
        turn = float(np.clip(turn, -1, 1))
        self.heading += (turn - SPEED * self.curvature()) * DT + self.gust * self.rng.normal()
        self.offset += SPEED * np.sin(self.heading) * DT
        self.t += 1
        off = abs(self.offset) > HALF_WIDTH or (abs(self.t - ROCK) < 10 and abs(self.offset) < 0.3)
        return self.obs(), 0.0 if off else 1.0, off, self.t >= self.length, {}


def expert(obs, side=0.0):
    """Turn with the road and straighten up, steering for the centre; from 100 steps before the rock, for a point
    that moves out to 0.6 m on one side by 50 steps before it, until 15 steps after it."""
    offset, heading, curvature, ahead = obs
    target = 0.6 * side * float(np.clip((1.0 - ahead) / 0.5, 0, 1)) if ahead > -0.15 else 0.0  # 0 to 0.6 m
    return float(np.clip(SPEED * curvature - 1.0 * (offset - target) - 2.0 * heading, -1, 1))


def drive(policy, seed, length=600):
    """One episode: its return, the states it visited, and whether it left the road."""
    env = Track(length)
    obs, states, over = env.reset(seed), [], False
    total = 0.0
    while not over:
        states.append(obs)
        obs, reward, off, truncated, _ = env.step(policy(obs))
        total, over = total + reward, off or truncated
    return total, np.array(states), off


def record(seeds, length=600):
    """Expert laps with noise 0.1 on the executed turn, as in s09; on each, the expert passes the rock on a side
    drawn at random, and its labels are its own turns, without the noise."""
    states, actions = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        side = rng.choice([-1.0, 1.0])
        lap = drive(lambda obs, side=side, rng=rng: expert(obs, side) + 0.1 * rng.normal(), seed, length)[1]
        states.append(lap)
        actions.append([expert(s, side) for s in lap])
    return np.concatenate(states), np.concatenate(actions)


class Clone:
    """A small network from state to turn, its inputs standardised by the training states' mean and sd."""

    def __init__(self, states, actions, seed=0, epochs=20):
        torch.manual_seed(seed)
        self.mean, self.sd = states.mean(0), states.std(0) + 1e-8
        self.net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        optimiser = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        x, y = self.inputs(states), torch.as_tensor(actions, dtype=torch.float32)
        for _ in range(epochs):
            for idx in torch.randperm(len(x)).split(256):
                loss = ((self.net(x[idx])[:, 0] - y[idx]) ** 2).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

    def inputs(self, states):
        return torch.as_tensor((states - self.mean) / self.sd, dtype=torch.float32)

    def predict(self, states):
        with torch.no_grad():
            return self.net(self.inputs(np.atleast_2d(states)))[:, 0].numpy()

    def __call__(self, obs):
        return float(self.predict(obs)[0])


class Mixture(Clone):
    """Two Gaussian modes: the network gives each a weight and a mean; the car follows the heavier one's mean."""

    def __init__(self, states, actions, seed=0, epochs=20):
        torch.manual_seed(seed)
        self.mean, self.sd = states.mean(0), states.std(0) + 1e-8
        self.net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
        self.log_std = nn.Parameter(torch.full((2,), -3.0))
        optimiser = torch.optim.Adam([*self.net.parameters(), self.log_std], lr=1e-3)
        x, y = self.inputs(states), torch.as_tensor(actions, dtype=torch.float32)
        for _ in range(epochs):
            for idx in torch.randperm(len(x)).split(256):
                loss = -self.density(x[idx]).log_prob(y[idx]).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

    def density(self, x):
        out = self.net(x)
        modes = torch.distributions.Normal(out[:, 2:], self.log_std.exp())
        return torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=out[:, :2]), modes)

    def predict(self, states):
        with torch.no_grad():
            out = self.net(self.inputs(np.atleast_2d(states)))
            return out[:, 2:].gather(1, out[:, :2].argmax(1, keepdim=True))[:, 0].numpy()


states, actions = record(range(40))
for name, model in (("one mean", Clone), ("two modes", Mixture)):
    policy = model(states, actions)
    runs = [drive(policy, road) for road in range(100, 120)]
    sides = [np.sign(s[ROCK, 0]) for _, s, off in runs if not off]
    print(f"{name:9s}: crashes on {sum(off for _, _, off in runs)} of 20 roads; "
          f"passes left {sides.count(-1.0)}, right {sides.count(1.0)}")
