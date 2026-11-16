"""Learning in imagination, Dreamer's shape at small scale: an actor and a critic trained only
on rollouts the world model imagines from latents of recorded pictures. Cached.

    trained_actor(kind="stochastic", steps=3000, horizon=15) -> Actor
    Actor(z) -> torque in [-2, 2];  swing_up(actor, world) -> real returns from plan.STARTS
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, swing
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402


def mlp(out):
    return nn.Sequential(nn.Linear(models.LATENT, 128), nn.ELU(), nn.Linear(128, 128),
                         nn.ELU(), nn.Linear(128, out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(1)

    def forward(self, z):
        return torch.tanh(self.net(z))[..., 0] * MAX_TORQUE


def imagine(world, actor, z, horizon):
    """Latents and rewards along the actor's own imagined rollout from z."""
    h, zs = torch.tanh(world.start(z)), [z]
    for _ in range(horizon):
        h, z, _ = world.step(z, h, actor(z))
        zs.append(z)
    zs = torch.stack(zs, 1)
    return zs, world.reward(zs)[..., 0] * 10


def lambda_returns(rewards, values, gamma=0.99, lam=0.95):
    """The lambda-returns of Book 4 over an imagined rollout: (B, horizon)."""
    out, last = [], values[:, -1]
    for t in reversed(range(rewards.shape[1] - 1)):
        last = rewards[:, t] + gamma * ((1 - lam) * values[:, t + 1] + lam * last)
        out.append(last)
    return torch.stack(out[::-1], 1)


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    world = models.trained_world(settings["kind"])
    for p in world.parameters():
        p.requires_grad_(False)
    d = pendpix.record()
    pics = torch.as_tensor(d["pictures"])
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    actor, critic = Actor(), mlp(1)
    a_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    c_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    returns = []
    for _ in range(settings["steps"]):
        e, t = torch.randint(0, len(pics), (64,), generator=g), \
            torch.randint(0, pics.shape[1] - 1, (64,), generator=g)
        z = world.posterior(torch.stack([pics[e, t], pics[e, t + 1]], 1))[0]
        zs, rewards = imagine(world, actor, z, settings["horizon"])
        target = lambda_returns(rewards, critic(zs)[..., 0])
        a_opt.zero_grad()
        (-target.mean()).backward()
        a_opt.step()
        c_opt.zero_grad()
        ((critic(zs[:, :-1].detach())[..., 0] - target.detach()) ** 2).mean().backward()
        c_opt.step()
        returns.append(rewards.sum(1).mean().item())
    stem = _stem(settings)
    atomic_save(actor.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"settings": settings, "seconds": time.perf_counter() - begin,
                 "imagined": float(np.mean(returns[-100:]))}, cache_dir() / f"{stem}.json")


def _stem(settings):
    key = fingerprint(Path(__file__), Path(models.__file__), Path(pendpix.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-wm-actor-{key}"


def trained_actor(kind="stochastic", steps=3000, horizon=15):
    settings = {"kind": kind, "steps": steps, "horizon": horizon}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    actor = Actor()
    actor.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    actor.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return actor.eval()


def swing_up(actor, world, steps=100):
    """The actor alone on the true pendulum, from the planner's five starts."""
    out = []
    for start in plan.STARTS:
        state = np.array(start, float)
        seen = [pendpix.picture(state[0])]
        state, _ = swing(state, 0.0)
        seen.append(pendpix.picture(state[0]))
        total = 0.0
        for _ in range(steps):
            with torch.no_grad():
                z = world.posterior(torch.as_tensor(np.stack(seen[-2:]))[None])[0]
                torque = float(actor(z)[0])
            state, reward = swing(state, torque)
            seen.append(pendpix.picture(state[0]))
            total += float(reward)
        out.append(total)
    return out


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
