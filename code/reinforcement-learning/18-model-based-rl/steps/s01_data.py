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
        loss = ((model(x[i]) - y[i]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


@torch.no_grad()
def errors(model, data):
    """Root mean squared error of each output (cos, sin, speed), and of the true change for scale."""
    pred = model(torch.from_numpy(np.concatenate([data[0], data[1]], axis=1))).numpy()
    return np.sqrt(((pred - data[2]) ** 2).mean(0)), np.sqrt(((data[2] - data[0]) ** 2).mean(0))


rng = np.random.default_rng(0)
torch.manual_seed(0)
train, test = collect(50, rng), collect(10, rng)
print(f"{len(train[0])} training transitions, {len(test[0])} test; speed from {train[0][:, 2].min():.1f} to "
      f"{train[0][:, 2].max():.1f}")
model = fit(make_model(), train, rng)
err, change = errors(model, test)
print("one-step error (cos, sin, speed):", np.round(err, 4), "; size of the next obs:",
      np.round(np.sqrt((test[2] ** 2).mean(0)), 3), "; size of the change:", np.round(change, 4))
