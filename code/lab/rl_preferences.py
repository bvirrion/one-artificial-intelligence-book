"""Rewards learned from preferences, taught in Book 4, chapter 15; Book 9 may call the first two functions.

The second half is chapter 13's pendulum agent, moved here unchanged, with two hooks for a learned reward. It lives
here, not in rl_ppo.py, because chapter 13's cached runs are keyed by the bytes of rl_ppo.py.
"""
import numpy as np
import torch
from torch import nn

from lab.rl_ppo import PPOConfig, gae, ppo_update


def pairwise_preference_loss(sum_a, sum_b, prefer_a, epsilon=0.1):
    """Bradley-Terry with a chance epsilon of an answer at random: P(a preferred) = (1 - epsilon) sigmoid(sum_a - sum_b)
    + epsilon / 2. Returns the mean cross-entropy against prefer_a, 1 where a was preferred, 0 for b, 0.5 for a tie.
    Both log-probabilities are computed in log space, so a large difference of sums cannot give log(0)."""
    d = sum_a - sum_b
    keep, guess = torch.log(torch.tensor(1.0 - epsilon)), torch.log(torch.tensor(epsilon / 2))
    log_a = torch.logaddexp(keep + nn.functional.logsigmoid(d), guess)
    log_b = torch.logaddexp(keep + nn.functional.logsigmoid(-d), guess)
    return -(prefer_a * log_a + (1 - prefer_a) * log_b).mean()


def preference_accuracy(sum_a, sum_b, prefer_a):
    """The share of pairs, ties left out, on which the larger sum belongs to the preferred segment."""
    decided = prefer_a != 0.5
    agree = (sum_a > sum_b) == (prefer_a > 0.5)
    return agree[decided].float().mean().item()


# Chapter 13's pendulum agent, as it was.

def _layer(inputs, outputs, gain):
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class Normaliser:
    """Running mean and variance of every observation seen in training; inputs centred, scaled, clipped at 10."""

    def __init__(self, dim):
        self.n, self.mean, self.var = 0, np.zeros(dim), np.ones(dim)

    def update(self, x):
        n, mean, var = len(x), x.mean(0), x.var(0)
        delta, total = mean - self.mean, self.n + n
        self.var = (self.var * self.n + var * n + delta**2 * self.n * n / total) / total
        self.mean, self.n = self.mean + delta * n / total, total

    def __call__(self, x):
        return torch.as_tensor(np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10), dtype=torch.float32)


class GaussianAgent(nn.Module):
    """Separate actor and critic, 64 x 64 tanh; a Gaussian head with one learned standard deviation."""

    def __init__(self, obs_dim=3, n_actions=1):
        super().__init__()

        def body():
            return [_layer(obs_dim, 64, np.sqrt(2)), nn.Tanh(), _layer(64, 64, np.sqrt(2)), nn.Tanh()]
        self.actor = nn.Sequential(*body(), _layer(64, n_actions, 0.01))
        self.critic = nn.Sequential(*body(), _layer(64, 1, 1.0))
        self.log_std = nn.Parameter(torch.zeros(n_actions))

    def policy(self, x):
        return torch.distributions.Independent(torch.distributions.Normal(self.actor(x), self.log_std.exp()), 1)

    def value(self, x):
        return self.critic(x)[..., 0]


def pendulum_return(agent, norm, seed, episodes=10):
    """Mean true return of the mean action over episodes of Pendulum, with the training statistics."""
    from lab.rl_control import MAX_TORQUE, Pendulum
    env, total = Pendulum(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            with torch.no_grad():
                a = agent.actor(norm(obs)).clamp(-1, 1).numpy()
            obs, reward, terminated, truncated, _ = env.step(MAX_TORQUE * a)
            total, over = total + reward, terminated or truncated
    return total / episodes


def train_pendulum(seed, steps=80_000, reward_fn=None, on_rollout=None, every=10, lr=3e-4, gamma=0.99, lam=0.95):
    """Chapter 13's PPO on 8 pendulums, 200 steps a rollout (one episode in each), 10 epochs of 32 minibatches.

    reward_fn(obs, actions) -> rewards, on raw T x 8 arrays, replaces the environment's reward in training.
    on_rollout(i, obs, true_rewards) is called after each rollout with raw T x 8 arrays.
    The dashboard reports the true return of the mean action, and the mean training reward per step.
    """
    from lab.rl_control import MAX_TORQUE, VecPendulum
    envs, horizon, scale = 8, 200, 1 - gamma
    torch.manual_seed(seed)
    agent, env, norm = GaussianAgent(), VecPendulum(envs, seed), Normaliser(3)
    cfg = PPOConfig(epochs=10, minibatches=32)
    optimiser = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    obs, rollouts, dashboard = env.reset(), steps // (envs * horizon), []
    for i in range(rollouts):
        optimiser.param_groups[0]["lr"] = lr * (1 - i / rollouts)
        cols = {k: [] for k in ("obs", "actions", "logp", "values", "next_values")}
        raw, raw_actions, true = [], [], []
        for _ in range(horizon):
            norm.update(obs)
            x = norm(obs)
            with torch.no_grad():
                dist = agent.policy(x)
                a = dist.sample()
                cols["logp"].append(dist.log_prob(a))
                cols["values"].append(agent.value(x))
            torque = MAX_TORQUE * a.clamp(-1, 1).numpy()
            raw.append(obs)
            raw_actions.append(torque)
            obs, r, _, _, info = env.step(torque)
            true.append(r)
            with torch.no_grad():
                cols["next_values"].append(agent.value(norm(info["final_obs"])))
            cols["obs"].append(x)
            cols["actions"].append(a)
        raw, raw_actions, true = np.array(raw), np.array(raw_actions), np.array(true)
        if on_rollout is not None:
            on_rollout(i, raw, true)
        rewards = true if reward_fn is None else reward_fn(raw, raw_actions)
        batch = {k: torch.stack(v) for k, v in cols.items()}
        batch["rewards"] = torch.as_tensor(rewards, dtype=torch.float32) * scale
        ends = torch.zeros(horizon, envs, dtype=torch.bool)
        ends[-1] = True  # every episode is cut by the time limit at the end of the rollout
        batch["advantages"], batch["returns"] = gae(batch["rewards"], batch["values"], batch["next_values"],
                                                    torch.zeros_like(ends), ends, gamma, lam)
        batch = {k: v.flatten(0, 1) for k, v in batch.items()}
        stats = ppo_update(agent.policy, agent.value, batch, optimiser, cfg)
        if (i + 1) % every == 0:
            dashboard.append({"steps": (i + 1) * envs * horizon, "return": pendulum_return(agent, norm, seed),
                              "train_reward": float(np.mean(rewards)), "true_reward": float(np.mean(true)), **stats})
    return agent, norm, dashboard
