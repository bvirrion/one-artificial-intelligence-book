"""SAC with a tuned temperature, as Book 4's chapter 12 builds it, trained on the pendulums of
pair.py with each episode's parameters drawn from `ranges` (one value: fixed), and cached.
With memory = m the policy sees its last m observations and actions, newest first.

    trained(ranges, seed=0, steps=24_000, memory=0) -> Controller: .start(n)  (obs) -> torques
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.rl_control import MAX_TORQUE
from lab.rl_replay import ReplayBuffer
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair  # noqa: E402

GAMMA, TAU, BATCH, WARMUP = 0.99, 0.005, 64, 1000


def mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, outputs),
    )


def soft_update(net, target):
    with torch.no_grad():
        for p, p_target in zip(net.parameters(), target.parameters(), strict=True):
            p_target.mul_(1 - TAU).add_(TAU * p)


def squash_correction(u):
    return 2 * (math.log(2) - u - nn.functional.softplus(-2 * u))


class SAC(nn.Module):
    def __init__(self, obs_dim, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.actor = mlp(obs_dim, 2)
        self.critic, self.critic2 = mlp(obs_dim + 1, 1), mlp(obs_dim + 1, 1)
        self.critic_target, self.critic2_target = (
            copy.deepcopy(self.critic),
            copy.deepcopy(self.critic2),
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = torch.optim.Adam(
            [*self.critic.parameters(), *self.critic2.parameters()], lr=1e-3
        )
        self.log_alpha = nn.Parameter(torch.zeros(1))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-3)

    def sample(self, s):
        mean, log_std = self.actor(s).chunk(2, -1)
        std = log_std.clamp(-5, 2).exp()
        u = mean + std * torch.randn_like(mean)
        logp = torch.distributions.Normal(mean, std).log_prob(u) - squash_correction(u)
        return torch.tanh(u), logp.sum(-1)

    def act(self, obs, explore=False):
        with torch.no_grad():
            s = torch.as_tensor(obs, dtype=torch.float32)
            if explore:
                return self.sample(s)[0].numpy()
            return torch.tanh(self.actor(s).chunk(2, -1)[0]).numpy()

    def update(self, s, a, r, s2):
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.sample(s2)
            x2 = torch.cat([s2, a2], 1)
            y = r + GAMMA * (
                torch.min(self.critic_target(x2), self.critic2_target(x2))[:, 0]
                - alpha * logp2
            )
        x = torch.cat([s, a], 1)
        critic_loss = ((self.critic(x)[:, 0] - y) ** 2).mean() + (
            (self.critic2(x)[:, 0] - y) ** 2
        ).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        a_new, logp = self.sample(s)
        xn = torch.cat([s, a_new], 1)
        actor_loss = (
            alpha * logp - torch.min(self.critic(xn), self.critic2(xn))[:, 0]
        ).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() - 1.0)).mean()  # target entropy -1
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        soft_update(self.critic, self.critic_target)
        soft_update(self.critic2, self.critic2_target)


def draw(ranges, rng):
    """One episode's parameters: each field uniform in its (low, high), or fixed."""
    values = {}
    for k in pair.Params._fields:
        lo, hi = ranges.get(k, (getattr(pair.sim(), k),) * 2)
        values[k] = float(rng.uniform(lo, hi))
    return pair.Params(**values)


class Controller:
    """The trained actor as a policy for pair.run: torques from observations, with the last
    `memory` observations and actions appended, newest first, if memory > 0."""

    def __init__(self, agent, memory):
        self.agent, self.memory = agent, memory

    def start(self, n):
        self.past = np.zeros((n, self.memory, 4), np.float32)

    def inputs(self, obs):
        return np.concatenate([obs, self.past.reshape(len(obs), -1)], 1)

    def remember(self, obs, a):
        if self.memory:
            self.past = np.concatenate(
                [np.concatenate([obs, a], 1)[:, None], self.past[:, :-1]], 1
            )

    def __call__(self, obs):
        a = self.agent.act(self.inputs(obs))
        self.remember(obs, a)
        return MAX_TORQUE * a[:, 0]


def _stem(settings):
    key = fingerprint(
        Path(__file__),
        Path(pair.__file__),
        sorted((k, str(v)) for k, v in settings.items()),
        torch.__version__,
    )
    return f"vrs-sim2real-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin, rng = time.perf_counter(), np.random.default_rng(settings["seed"])
    memory = settings["memory"]
    agent = SAC(3 + 4 * memory, settings["seed"])
    policy = Controller(agent, memory)
    buffer = ReplayBuffer(settings["steps"], (3 + 4 * memory,), (1,), settings["seed"])
    t = 0
    while t < settings["steps"]:
        env = pair.Pendulums(draw(settings["ranges"], rng), [int(rng.integers(1 << 30))])
        policy.start(1)
        for _ in range(min(pair.STEPS, settings["steps"] - t)):
            obs = env.obs()
            s = policy.inputs(obs)
            if t < WARMUP:
                a = rng.uniform(-1, 1, (1, 1)).astype(np.float32)
            else:
                a = agent.act(s, explore=True)
            angle, speed = env.state[0]
            wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
            reward = -(wrapped**2 + 0.1 * speed**2 + 0.001 * (MAX_TORQUE * a[0, 0]) ** 2)
            policy.remember(obs, a)
            env.step(MAX_TORQUE * a[:, 0])
            buffer.add(s[0], a[0], reward, policy.inputs(env.obs())[0], 0.0)
            if t >= WARMUP:
                agent.update(*(torch.as_tensor(x) for x in buffer.sample(BATCH)[:4]))
            t += 1
    report = {"settings": settings, "seconds": time.perf_counter() - begin}
    atomic_save(agent.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(ranges, seed=0, steps=24_000, memory=0):
    settings = {
        "ranges": {k: list(v) for k, v in sorted(ranges.items())},
        "seed": seed,
        "steps": steps,
        "memory": memory,
    }
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    agent = SAC(3 + 4 * memory, seed)
    agent.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    policy = Controller(agent, memory)
    policy.seconds = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))[
        "seconds"
    ]
    return policy


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
