import copy

import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, Pendulum, pendulum_obs, swing
from lab.rl_replay import ReplayBuffer
from torch import nn

GAMMA, TAU, BATCH, WARMUP, NOISE = 0.99, 0.005, 64, 1000, 0.1
DELAY, SMOOTH, SMOOTH_CLIP = 2, 0.2, 0.5  # actor and targets move every DELAY critic updates


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, outputs))


def soft_update(net, target):
    """Move every target weight a fraction TAU of the way towards the live weight."""
    with torch.no_grad():
        for p, p_target in zip(net.parameters(), target.parameters(), strict=True):
            p_target.mul_(1 - TAU).add_(TAU * p)


class TD3:
    def __init__(self, obs_dim, act_dim, seed):
        torch.manual_seed(seed)
        self.actor, self.critic = mlp(obs_dim, act_dim), mlp(obs_dim + act_dim, 1)
        self.critic2 = mlp(obs_dim + act_dim, 1)  # a second critic, initialised differently
        self.actor_target, self.critic_target = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        self.critic2_target = copy.deepcopy(self.critic2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = torch.optim.Adam([*self.critic.parameters(), *self.critic2.parameters()], lr=1e-3)
        self.updates = 0

    def target_value(self, x2):
        """Clipped double Q-learning: the smaller of the two target critics."""
        return torch.min(self.critic_target(x2), self.critic2_target(x2))[:, 0]

    def act(self, obs, explore=False, rng=None):
        """The deterministic action in [-1, 1]; with explore, plus Gaussian noise, clipped."""
        with torch.no_grad():
            a = torch.tanh(self.actor(torch.as_tensor(obs, dtype=torch.float32))).numpy()
        return np.clip(a + NOISE * rng.normal(size=a.shape), -1, 1) if explore else a

    def update(self, s, a, r, s2, terminated):
        with torch.no_grad():
            a2 = torch.tanh(self.actor_target(s2))
            noise = (SMOOTH * torch.randn_like(a2)).clamp(-SMOOTH_CLIP, SMOOTH_CLIP)
            a2 = (a2 + noise).clamp(-1, 1)  # target policy smoothing
            y = r + GAMMA * (1 - terminated) * self.target_value(torch.cat([s2, a2], 1))
        x = torch.cat([s, a], 1)
        critic_loss = ((self.critic(x)[:, 0] - y) ** 2).mean() + ((self.critic2(x)[:, 0] - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.updates += 1
        if self.updates % DELAY:
            return
        actor_loss = -self.critic(torch.cat([s, torch.tanh(self.actor(s))], 1)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        soft_update(self.actor, self.actor_target)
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


def probe(agent, buffer, n=20, horizon=600):
    """At n states from the buffer: the critic's Q(s, mu(s)), and the discounted return the actor really gets."""
    s = buffer.s[np.random.default_rng(99).integers(0, buffer.size, n)]
    with torch.no_grad():
        q = agent.critic(torch.cat([torch.as_tensor(s), torch.as_tensor(agent.act(s))], 1))[:, 0].numpy()
    state, truth = np.stack([np.arctan2(s[:, 1], s[:, 0]), s[:, 2]], 1).astype(float), np.zeros(n)
    for k in range(horizon):  # past the 200-step limit: the critic values an endless future
        state, reward = swing(state, MAX_TORQUE * agent.act(pendulum_obs(state))[:, 0])
        truth += GAMMA**k * reward
    return float(q.mean()), float(truth.mean())


def train(agent, make_env, scale, seed, steps, every=2000, probe=None):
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
            history.append((t + 1, evaluate(agent, make_env, scale)) + (probe(agent, buffer) if probe else ()))
    return history


agent = TD3(3, 1, seed=0)
print("TD3 on Pendulum, seed 0; Q and the true discounted value at 20 states from the buffer")
print("   steps   return       Q    true  Q - true")
for t, score, q, truth in train(agent, Pendulum, MAX_TORQUE, seed=0, steps=20_000, probe=probe):
    print(f"  {t:6,d}  {score:7.1f}  {q:6.1f}  {truth:6.1f}  {q - truth:8.1f}")
