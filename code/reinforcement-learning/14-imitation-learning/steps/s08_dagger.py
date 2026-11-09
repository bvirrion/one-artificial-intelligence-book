import numpy as np
import torch
from torch import nn

DT, SPEED, HALF_WIDTH = 0.1, 1.0, 1.0  # a step of 0.1 s at 1 m/s on a road 2 m wide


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

    def obs(self):
        return np.array([self.offset, self.heading, self.curvature()])

    def step(self, turn):
        turn = float(np.clip(turn, -1, 1))
        self.heading += (turn - SPEED * self.curvature()) * DT + self.gust * self.rng.normal()
        self.offset += SPEED * np.sin(self.heading) * DT
        self.t += 1
        off = abs(self.offset) > HALF_WIDTH
        return self.obs(), 0.0 if off else 1.0, off, self.t >= self.length, {}


def expert(obs):
    """Turn with the road, steer back towards the centre, and straighten up."""
    offset, heading, curvature = obs
    return float(np.clip(SPEED * curvature - 1.0 * offset - 2.0 * heading, -1, 1))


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


def record(policy, seeds, length=600):
    """Drive with policy on the roads of seeds; label every state it visits with the expert's action."""
    states = np.concatenate([drive(policy, seed, length)[1] for seed in seeds])
    return states, np.array([expert(s) for s in states])


class Clone:
    """A small network from state to turn, its inputs standardised by the training states' mean and sd."""

    def __init__(self, states, actions, seed=0, epochs=20):
        torch.manual_seed(seed)
        self.mean, self.sd = states.mean(0), states.std(0) + 1e-8
        self.net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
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


def dagger(states, actions, iterations, laps=10, seed=0):
    """Train, drive the learner on new roads, ask the expert what it would have done there, add, retrain."""
    learner = Clone(states, actions, seed)
    for i in range(iterations):
        roads = range(1000 + laps * i, 1000 + laps * (i + 1))
        new_states, new_actions = record(learner, roads)  # the learner drives; the expert only labels
        states, actions = np.concatenate([states, new_states]), np.concatenate([actions, new_actions])
        learner = Clone(states, actions, seed)
        yield i + 1, len(states), learner


def off_road(policy, roads=range(100, 120), length=2000):
    return sum(drive(policy, road, length)[2] for road in roads)


states, actions = record(expert, range(40))
print(f"cloning, {len(states)} labels: off the road on {off_road(Clone(states, actions))} of 20 roads")
for i, labels, learner in dagger(states, actions, iterations=3):
    print(f"DAgger iteration {i}, {labels} labels: off the road on {off_road(learner)} of 20 roads")
