import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, VecPendulum
from lab.rl_ppo import clipped_policy_loss, gae
from torch import nn

ENVS, T, GAMMA, LAM, EPOCHS, MINIBATCH = 8, 200, 0.99, 0.95, 10, 64  # batches of 1,600 steps


class Gaussian(nn.Module):
    """A mean from a network, a standard deviation per action dimension, learned but the same in every state."""

    def __init__(self):
        super().__init__()
        self.mean = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.distributions.Normal(self.mean(x), self.log_std.exp())


def train(seed, steps):
    torch.manual_seed(seed)
    policy = Gaussian()
    critic = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()), lr=3e-4)
    env, history = VecPendulum(ENVS, seed), []
    obs = env.reset()
    for _ in range(steps // (ENVS * T)):
        cols = [[] for _ in range(5)]
        for _ in range(T):
            with torch.no_grad():
                a = policy(torch.as_tensor(obs, dtype=torch.float32)).sample()
            nxt, r, term, trunc, info = env.step(MAX_TORQUE * a.clamp(-1, 1).numpy())
            for col, y in zip(cols, (obs, a, r / 10, info["final_obs"], trunc), strict=True):
                col.append(np.asarray(y))
            obs = nxt
        x, a, r, finals, ends = (torch.as_tensor(np.array(c), dtype=torch.float32) for c in cols)
        with torch.no_grad():
            adv, ret = gae(r, critic(x)[..., 0], critic(finals)[..., 0], torch.zeros_like(ends), ends, GAMMA, LAM)
            logp_old = policy(x).log_prob(a).sum(-1)
        history.append(float(r.sum() * 10 / ends.sum()))  # mean return of the episodes in this batch
        x, a, adv, ret, logp_old = (z.reshape(-1, *z.shape[2:]) for z in (x, a, adv, ret, logp_old))
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(x)).split(MINIBATCH):
                loss = clipped_policy_loss(policy(x[idx]).log_prob(a[idx]).sum(-1), logp_old[idx], adv[idx])[0]
                loss = loss + 0.5 * ((critic(x[idx])[:, 0] - ret[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    return history


history = train(0, 100_000)
print("PPO on Pendulum, seed 0: mean return per batch of 1,600 steps (8 episodes)")
for k in range(0, len(history), 6):
    print(f"  after {(k + 1) * ENVS * T:7,d} steps: {history[k]:8.1f}")
print(f"  after {len(history) * ENVS * T:7,d} steps: {history[-1]:8.1f}")
