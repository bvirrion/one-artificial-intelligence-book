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


def score(step, obs, seqs):
    x, total = np.repeat(obs[None].astype(np.float32), len(seqs), axis=0), np.zeros(len(seqs))
    for t in range(seqs.shape[1]):
        total += reward(x, seqs[:, t])
        x = step(x, seqs[:, t])
    return total


def cem(step, obs, rng, n=100, elites=10, iterations=5, horizon=15):
    """The cross-entropy method: sample n sequences from a Gaussian per step, keep the best `elites`, refit the
    Gaussian to them, repeat. Returns the last mean sequence and its predicted return."""
    mean, std = np.zeros((horizon, 1), np.float32), np.full((horizon, 1), 1.0, np.float32)
    for _ in range(iterations):
        seqs = np.clip(mean + std * rng.standard_normal((n, horizon, 1)), -2, 2).astype(np.float32)
        best = seqs[np.argsort(score(step, obs, seqs))[-elites:]]
        mean, std = best.mean(0), best.std(0) + 1e-3
    return mean, score(step, obs, mean[None])[0]


def merge(a, b):
    return tuple(np.concatenate([x, y]) for x, y in zip(a, b, strict=True))


def mbrl(seed, iterations=8, fit_steps=1500, log=print):
    """The loop: one episode of random torques, then each iteration fits a new model to all the data so far and plays
    one episode with model predictive control by CEM, which joins the data. Returns the last model."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = collect(1, rng)
    for it in range(1, iterations + 1):
        model = fit(DeltaModel(data), data, rng, steps=fit_steps)
        step = model_step(model)
        played = collect(1, rng, act=lambda o, s=step: cem(step=s, obs=o, rng=rng, iterations=3)[0][0])
        data = merge(data, played)
        log(it, len(data[0]), float(played[3].sum()))
    return model


def ensemble(data, rng, members=5, steps=1500):
    """members models, each fitted to a bootstrap resample of the data, from its own initial weights."""
    models = []
    for _ in range(members):
        rows = rng.integers(len(data[0]), size=len(data[0]))  # one draw of rows for all four arrays
        sample = tuple(x[rows] for x in data)
        models.append(fit(DeltaModel(sample), sample, rng, steps=steps))
    return models


@torch.no_grad()
def spread(models, obs, u):
    """The members' predictions (members, n, 3), their mean and their disagreement: the mean over the outputs of the
    standard deviation across members."""
    x = torch.from_numpy(np.concatenate([obs, u], axis=-1).astype(np.float32))
    preds = np.stack([m(x).numpy() for m in models])
    return preds, preds.mean(0), preds.std(0).mean(-1)


rng = np.random.default_rng(0)
torch.manual_seed(0)
train = collect(5, rng)
models = ensemble(train, rng)
test = collect(20, rng)
_, mean, disagreement = spread(models, test[0], test[1])
error = np.sqrt(((mean - test[2]) ** 2).mean(-1))
print(f"5 members on {len(train[0])} random transitions; {len(test[0])} new ones")
print(f"correlation of disagreement and true error: {np.corrcoef(disagreement, error)[0, 1]:.2f}; "
      f"of their ranks: {np.corrcoef(disagreement.argsort().argsort(), error.argsort().argsort())[0, 1]:.2f}")
order = np.argsort(disagreement)
for q, part in enumerate(np.array_split(order, 5), 1):
    print(f"  fifth {q} by disagreement: disagreement {disagreement[part].mean():.4f}, "
          f"true error {error[part].mean():.4f}, "
          f"speed {np.abs(test[0][part, 2]).mean():.1f}")
