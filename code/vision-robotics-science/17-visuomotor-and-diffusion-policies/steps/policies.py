"""Ch. 17's policies: a small CNN with a spatial softmax reads the picture, the hand's state
joins its keypoints, and one of three heads gives a chunk of `horizon` hand velocities:
"regress" (mean squared error), "mixture" (two Gaussian modes) or "diffusion" (a denoiser of
lab/denoisers.py sampled with lab/diffusion.py). Trained once and cached.

    demos(n=200, seed=0) -> images, states, actions, sides, episodes (a row per decision)
    trained(head, horizon=1, seed=0, steps=4000, flip=False, timeless=False) -> Policy
    Policy.chunk(images, states, generator, steps=None) -> (B, horizon, 2) in m/s
The tests of a trained policy are in rollout.py, so that changing them retrains nothing.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import arm_contact, denoisers, diffusion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pushtask  # noqa: E402

CENTRE, SPEED, T = np.array([0.8, -0.3, 0.0, 0.0], np.float32), pushtask.SPEED, 50


def _demos(n, seed):
    rng, rows = np.random.default_rng(seed), [[], [], [], [], []]
    for k in range(n):
        side = 1 if rng.random() < 0.5 else -1
        _, images, states, actions = pushtask.demonstrate(10_000 * seed + k, side)
        for row, part in zip(rows, (images, states, actions, np.full(len(actions), side),
                                    np.full(len(actions), k)), strict=True):
            row.append(part)
    return [np.concatenate(r) for r in rows]


def demos(n=200, seed=0):
    """n demonstrations, each going over or under the obstacle with probability 1/2: images,
    states, actions, sides and episode numbers, one row per decision. Generated once."""
    settings = {"demos": n, "seed": seed}
    stem = f"vrs-pushdemos-{n}-{seed}-" + fingerprint(
        Path(pushtask.__file__), Path(arm_contact.__file__), sorted(settings.items()))
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)],
                       outputs=(".pt",))
    rows = torch.load(cache / f"{stem}.pt", weights_only=True)
    return [rows[k].numpy() for k in ("images", "states", "actions", "sides", "episodes")]


def _save_demos(settings):
    rows = _demos(settings["demos"], settings["seed"])
    names = ("images", "states", "actions", "sides", "episodes")
    stem = f"vrs-pushdemos-{settings['demos']}-{settings['seed']}-" + fingerprint(
        Path(pushtask.__file__), Path(arm_contact.__file__), sorted(settings.items()))
    atomic_save({k: torch.from_numpy(np.ascontiguousarray(r))
                 for k, r in zip(names, rows, strict=True)}, cache_dir() / f"{stem}.pt")


def chunks(actions, episodes, horizon):
    """For each decision, its next `horizon` actions in its episode (the last repeated)."""
    out = np.empty((len(actions), horizon, 2), np.float32)
    for i in range(len(actions)):
        j = [min(i + h, i + np.flatnonzero(episodes[i:i + horizon] == episodes[i])[-1])
             for h in range(horizon)]
        out[i] = actions[j]
    return out


class Encoder(nn.Module):
    """Three convolutions, then a spatial softmax: each of 32 channels becomes the expected
    (x, y) of its activation, a keypoint; the hand's state is appended."""

    def __init__(self, features=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
                                  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1, 1))
        grid = torch.linspace(-1, 1, 16)
        self.register_buffer("gx", grid.repeat(16))
        self.register_buffer("gy", grid.repeat_interleave(16))
        self.out = nn.Sequential(nn.Linear(64 + 4, features), nn.ReLU())

    def forward(self, images, states):
        h = self.conv(images.float() / 255).flatten(2)               # (B, 32, 256)
        p = h.softmax(-1)
        keys = torch.cat([p @ self.gx, p @ self.gy], 1)              # (B, 64)
        return self.out(torch.cat([keys, (states - torch.tensor(CENTRE)) * 2], 1))


class Policy(nn.Module):
    def __init__(self, head, horizon=1, timeless=False):
        super().__init__()
        self.head, self.horizon, self.timeless = head, horizon, timeless
        self.encoder, dim = Encoder(), 2 * horizon
        if head == "regress":
            self.net = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, dim))
        elif head == "mixture":
            self.net = nn.Sequential(nn.Linear(128, 256), nn.ReLU(),
                                     nn.Linear(256, 2 + 2 * dim + 2))
        else:
            self.net = denoisers.MLPDenoiser(dim, width=256, depth=3, cond_dim=128)
            self.schedule = diffusion.cosine_schedule(T)

    def denoiser(self, x, t, cond):
        return self.net(x, t * 0 if self.timeless else t, cond)

    def loss(self, images, states, target, generator):
        f, y = self.encoder(images, states), target.flatten(1) / SPEED
        if self.head == "regress":
            return F.mse_loss(self.net(f), y)
        if self.head == "mixture":
            logits, means, logstd = self.mixture(f)
            sq = ((y[:, None] - means) ** 2).sum(-1)
            d = y.shape[1]
            logp = -0.5 * sq * torch.exp(-2 * logstd) - d * logstd + logits.log_softmax(-1)
            return -torch.logsumexp(logp, -1).mean()
        return diffusion.diffusion_loss(self.denoiser, self.schedule, y, generator, cond=f)

    def mixture(self, f):
        out, d = self.net(f), 2 * self.horizon
        return out[:, :2], out[:, 2:2 + 2 * d].reshape(-1, 2, d), out[:, -2:].clamp(-5, 2)

    def chunk(self, images, states, generator, steps=None):
        with torch.no_grad():
            f = self.encoder(torch.as_tensor(images), torch.as_tensor(states))
            if self.head == "regress":
                y = self.net(f)
            elif self.head == "mixture":
                logits, means, _ = self.mixture(f)
                pick = torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
                y = means[torch.arange(len(f)), pick]
            elif steps is None:
                y = diffusion.ddpm_sample(self.denoiser, self.schedule,
                                          (len(f), 2 * self.horizon), generator, cond=f)
            else:
                y = diffusion.ddim_sample(self.denoiser, self.schedule,
                                          (len(f), 2 * self.horizon), generator,
                                          steps=steps, cond=f)
        return (y.clamp(-1.5, 1.5) * SPEED).reshape(len(f), self.horizon, 2).numpy()


def _stem(settings):
    key = fingerprint(Path(__file__), Path(pushtask.__file__), Path(arm_contact.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-push-{settings['head']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    images, states, actions, _, episodes = demos()
    if settings["flip"]:
        images = images[..., ::-1].copy()
    target = torch.tensor(chunks(actions, episodes, settings["horizon"]))
    images, states = torch.tensor(images), torch.tensor(states)
    torch.manual_seed(settings["seed"])
    policy = Policy(settings["head"], settings["horizon"], settings["timeless"])
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(settings["seed"])
    losses = []
    for _ in range(settings["steps"]):
        i = torch.randint(0, len(images), (64,), generator=g)
        loss = policy.loss(images[i], states[i], target[i], g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    report = {"settings": settings, "seconds": time.perf_counter() - begin,
              "loss": float(np.mean(losses[-200:]))}
    atomic_save(policy.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(head, horizon=1, seed=0, steps=4000, flip=False, timeless=False):
    settings = {"head": head, "horizon": horizon, "seed": seed, "steps": steps, "flip": flip,
                "timeless": timeless}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    policy = Policy(head, horizon, timeless)
    policy.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    policy.seconds, policy.final_loss = report["seconds"], report["loss"]
    return policy.eval()


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    _save_demos(job) if "demos" in job else _train(job)
