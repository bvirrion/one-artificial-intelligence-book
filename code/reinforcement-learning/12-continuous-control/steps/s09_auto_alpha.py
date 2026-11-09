import copy
import math

import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, Pendulum
from lab.rl_replay import ReplayBuffer
from torch import nn

GAMMA, TAU, BATCH, WARMUP = 0.99, 0.005, 64, 1000


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, outputs))


def soft_update(net, target):
    """Move every target weight a fraction TAU of the way towards the live weight."""
    with torch.no_grad():
        for p, p_target in zip(net.parameters(), target.parameters(), strict=True):
            p_target.mul_(1 - TAU).add_(TAU * p)


def squash_correction(u):
    """log(1 - tanh(u)^2), in the form that stays finite for large u (s07)."""
    return 2 * (math.log(2) - u - nn.functional.softplus(-2 * u))


class SAC:
    def __init__(self, obs_dim, act_dim, seed):
        torch.manual_seed(seed)
        self.actor = mlp(obs_dim, 2 * act_dim)  # a mean and a log standard deviation per action
        self.critic, self.critic2 = mlp(obs_dim + act_dim, 1), mlp(obs_dim + act_dim, 1)
        self.critic_target, self.critic2_target = copy.deepcopy(self.critic), copy.deepcopy(self.critic2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = torch.optim.Adam([*self.critic.parameters(), *self.critic2.parameters()], lr=1e-3)
        self.log_alpha = torch.zeros(1, requires_grad=True)  # alpha starts at 1
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-3)
        self.alpha, self.target_entropy, self.entropy = 1.0, -float(act_dim), float("nan")

    def sample(self, s):
        """A reparameterised action a = tanh(mean + std * noise), and its log-probability."""
        mean, log_std = self.actor(s).chunk(2, -1)
        std = log_std.clamp(-5, 2).exp()
        u = mean + std * torch.randn_like(mean)  # gradients flow through mean and std
        logp = torch.distributions.Normal(mean, std).log_prob(u) - squash_correction(u)
        return torch.tanh(u), logp.sum(-1)

    def act(self, obs, explore=False, rng=None):
        """tanh of the mean; with explore, a sample from the policy itself."""
        with torch.no_grad():
            s = torch.as_tensor(obs, dtype=torch.float32)
            return (self.sample(s)[0] if explore else torch.tanh(self.actor(s).chunk(2, -1)[0])).numpy()

    def q(self, s, a):
        x = torch.cat([s, a], 1)
        return torch.min(self.critic(x), self.critic2(x))[:, 0]

    def update(self, s, a, r, s2, terminated):
        with torch.no_grad():
            a2, logp2 = self.sample(s2)
            x2 = torch.cat([s2, a2], 1)
            soft_value = torch.min(self.critic_target(x2), self.critic2_target(x2))[:, 0] - self.alpha * logp2
            y = r + GAMMA * (1 - terminated) * soft_value
        x = torch.cat([s, a], 1)
        critic_loss = ((self.critic(x)[:, 0] - y) ** 2).mean() + ((self.critic2(x)[:, 0] - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        a_new, logp = self.sample(s)
        actor_loss = (self.alpha * logp - self.q(s, a_new)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.alpha, self.entropy = self.log_alpha.exp().item(), -logp.mean().item()
        soft_update(self.critic, self.critic_target)
        soft_update(self.critic2, self.critic2_target)


def evaluate(agent, make_env, scale, episodes=10):
    """Mean return of the deterministic policy over fixed starts (seeds 1000 to 1009)."""
    total = 0.0
    for e in range(episodes):
        env = make_env()
        obs, over = env.reset(1000 + e), False
        while not over:
            obs, reward, terminated, truncated, _ = env.step(scale * agent.act(obs))
            total, over = total + reward, terminated or truncated
    return total / episodes


def train(agent, make_env, scale, seed, steps, every=2000):
    env, rng = make_env(), np.random.default_rng(seed)
    buffer = ReplayBuffer(steps, env.obs_shape, env.action_shape, seed)
    obs, history = env.reset(seed), []
    for t in range(steps):
        a = rng.uniform(-1, 1, env.action_shape) if t < WARMUP else agent.act(obs, True, rng)
        obs2, reward, terminated, truncated, _ = env.step(scale * a)
        buffer.add(obs, a, reward, obs2, terminated)  # the buffer keeps a in [-1, 1], as the actor outputs it
        obs = env.reset() if terminated or truncated else obs2
        if t >= WARMUP:
            agent.update(*(torch.as_tensor(x) for x in buffer.sample(BATCH)))
        if (t + 1) % every == 0:
            history.append((t + 1, evaluate(agent, make_env, scale), agent.alpha, agent.entropy))
    return history


agent = SAC(3, 1, seed=0)
print(f"SAC on Pendulum, seed 0, alpha tuned towards an entropy of {agent.target_entropy}")
print("   steps   return   alpha  entropy")
for t, score, alpha, entropy in train(agent, Pendulum, MAX_TORQUE, seed=0, steps=10_000, every=1000):
    print(f"  {t:6,d}  {score:7.1f}  {alpha:6.3f}  {entropy:7.2f}")
