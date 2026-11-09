import numpy as np
import torch
from lab.rl_control import Pendulum
from torch import nn


def collect(episodes, rng, act=None):
    """Transitions of whole 200-step episodes: arrays obs (n, 3), action (n, 1), next obs (n, 3), reward (n,).
    Actions are uniform random torques unless act(obs) is given."""
    env, rows = Pendulum(), []
    for _ in range(episodes):
        obs = env.reset(seed=int(rng.integers(2**31)))
        for _ in range(env.limit):
            a = rng.uniform(-2, 2, 1) if act is None else act(obs)
            nxt, r, _, _, _ = env.step(a)
            rows.append((obs, a, nxt, r))
            obs = nxt
    obs, a, nxt, r = (np.array(x, dtype=np.float32) for x in zip(*rows, strict=True))
    return obs, a, nxt, r


def make_model():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))


def fit(model, data, rng, steps=3000, batch=256):
    """Regress the next observation on (obs, action) by mean squared error."""
    x = torch.from_numpy(np.concatenate([data[0], data[1]], axis=1))
    y = torch.from_numpy(data[2])
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.from_numpy(rng.integers(len(x), size=batch))
        loss = model.loss(x[i], y[i]) if hasattr(model, "loss") else ((model(x[i]) - y[i]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


@torch.no_grad()
def errors(model, data):
    """Root mean squared error of each output (cos, sin, speed), and of the true change for scale."""
    pred = model(torch.from_numpy(np.concatenate([data[0], data[1]], axis=1))).numpy()
    return np.sqrt(((pred - data[2]) ** 2).mean(0)), np.sqrt(((data[2] - data[0]) ** 2).mean(0))


class DeltaModel(nn.Module):
    """Predicts the change of the observation, from standardised inputs, as a standardised output; returns the next
    observation. The scales come from the training data."""

    def __init__(self, data):
        super().__init__()
        x, d = np.concatenate([data[0], data[1]], axis=1), data[2] - data[0]
        for name, v in (("x_mean", x.mean(0)), ("x_std", x.std(0)), ("d_mean", d.mean(0)), ("d_std", d.std(0))):
            self.register_buffer(name, torch.from_numpy(v))
        self.net = make_model()

    def forward(self, x):
        return x[:, :3] + self.d_mean + self.d_std * self.net((x - self.x_mean) / self.x_std)

    def loss(self, x, y):
        """The error on the standardised change, so that each output counts alike."""
        return (((self.net((x - self.x_mean) / self.x_std) - (y - x[:, :3] - self.d_mean) / self.d_std)) ** 2).mean()


@torch.no_grad()
def rollout(model, obs, actions):
    """Open loop: from obs (n, 3), apply actions (n, k, 1) through the model; returns the k predicted obs (n, k, 3)."""
    out, x = [], torch.from_numpy(obs)
    for t in range(actions.shape[1]):
        x = model(torch.cat([x, torch.from_numpy(actions[:, t])], dim=1))
        out.append(x)
    return torch.stack(out, dim=1).numpy()


def angle(obs):
    return np.arctan2(obs[..., 1], obs[..., 0])


rng = np.random.default_rng(0)
torch.manual_seed(0)
train, test = collect(50, rng), collect(10, rng)
obs, actions, nxt = (x.reshape(10, 200, -1) for x in test[:3])
starts = [0, 50, 100]  # three starting points in each test episode, 100 steps of its own actions after each
true = np.concatenate([nxt[:, s:s + 100] for s in starts])
for name, model in (("next obs, raw inputs", make_model()), ("change, standardised", DeltaModel(train))):
    fit(model, train, rng)
    pred = np.concatenate([rollout(model, obs[:, s], actions[:, s:s + 100]) for s in starts])
    print(name)
    for k in (1, 5, 10, 30, 100):
        gap = np.degrees(np.abs((angle(pred[:, k - 1]) - angle(true[:, k - 1]) + np.pi) % (2 * np.pi) - np.pi))
        radius = np.hypot(pred[:, k - 1, 0], pred[:, k - 1, 1])
        print(f"  k = {k:3d}: angle error median {np.median(gap):5.1f} degrees, worst {gap.max():5.1f}; "
              f"cos^2 + sin^2 from {radius.min() ** 2:.2f} to {radius.max() ** 2:.2f}")
