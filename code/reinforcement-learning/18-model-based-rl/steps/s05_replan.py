import numpy as np
import torch
from lab.rl_control import Pendulum, pendulum_obs, swing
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


def reward(obs, u):
    """The pendulum's reward for torque u in the state seen as obs: the planner knows it; the dynamics are learnt."""
    return -(angle(obs) ** 2 + 0.1 * obs[..., 2] ** 2 + 0.001 * np.clip(u[..., 0], -2, 2) ** 2)


def true_step(obs, u):
    state = np.stack([angle(obs), obs[..., 2]], axis=-1)
    return pendulum_obs(swing(state, u[..., 0])[0]).astype(np.float32)


def model_step(model):
    @torch.no_grad()
    def step(obs, u):
        return model(torch.from_numpy(np.concatenate([obs, u], axis=-1).astype(np.float32))).numpy()
    return step


def shoot(step, obs, rng, n=500, horizon=15):
    """Random shooting: n random torque sequences, each scored by its predicted return; the best one and its score."""
    seqs = rng.uniform(-2, 2, (n, horizon, 1)).astype(np.float32)
    x, total = np.repeat(obs[None].astype(np.float32), n, axis=0), np.zeros(n)
    for t in range(horizon):
        total += reward(x, seqs[:, t])
        x = step(x, seqs[:, t])
    best = int(total.argmax())
    return seqs[best], total[best]


def episode(plan, seed, every=1):
    """One 200-step episode from a fixed start. Every `every` steps, plan from the current observation and play the
    plan's first `every` torques without looking: every = 1 is model predictive control."""
    env = Pendulum()
    obs, total, queue = env.reset(seed=seed), 0.0, []
    for _ in range(env.limit):
        if not queue:
            queue = list(plan(obs)[:every])
        obs, r, _, _, _ = env.step(queue.pop(0))
        total += r
    return total


STARTS = range(1000, 1005)  # five of the fixed starts of chapter 12


rng = np.random.default_rng(0)
torch.manual_seed(0)
train = collect(50, rng)
step = model_step(fit(DeltaModel(train), train, rng))
for horizon, every in ((15, 1), (15, 5), (15, 15), (50, 50), (200, 200)):
    returns = [episode(lambda o, h=horizon: shoot(step, o, rng, horizon=h)[0], seed, every) for seed in STARTS]
    print(f"plan {horizon:3d} steps ahead, replan every {every:3d}: mean return {np.mean(returns):7.1f}, "
          f"worst {min(returns):7.1f}")
