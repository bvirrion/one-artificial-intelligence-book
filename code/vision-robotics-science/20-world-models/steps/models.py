"""Chapter 20's models of the pendulum's pictures, trained once each and cached.

    data(distract=False, rounds=0) -> episodes of pendpix.record, plus the planner's own
        episodes after `rounds` rounds of collecting and refitting
    trained_pixels() -> Pixels: the next picture from the last two and the torque
    trained_world(kind, distract=False, rounds=0, steps=3000) -> World, where kind is
        "deterministic": an encoder's latent, a GRU transition, a decoder, a reward head
        "stochastic":    the latent drawn from a Gaussian, with a KL term to the transition
        "latent":        no decoder: the transition predicts the encoder's next latent
        "variance":      as "latent", with a term that keeps every latent dimension spread
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import rl_control
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pendpix  # noqa: E402
import plan  # noqa: E402

LATENT, HIDDEN, SPAN = 16, 128, 12          # latent size; GRU width; steps per sequence


def conv_encoder(out):
    """Two stacked 32 x 32 pictures -> a vector."""
    return nn.Sequential(nn.Conv2d(2, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1),
                         nn.ReLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(64 * 16, out))


def conv_decoder(inp):
    """A vector -> one 32 x 32 picture, as logits of each pixel's brightness."""
    return nn.Sequential(nn.Linear(inp, 64 * 16), nn.Unflatten(1, (64, 4, 4)), nn.ReLU(),
                         nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),
                         nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                         nn.ConvTranspose2d(32, 1, 4, 2, 1))


class Pixels(nn.Module):
    """The next picture from the last two and the torque, all in pixels."""

    def __init__(self):
        super().__init__()
        self.encode, self.decode = conv_encoder(256), conv_decoder(256 + 1)

    def forward(self, two, torque):
        h = self.encode(two)
        return self.decode(torch.cat([h, torque[:, None] / 2], 1))[:, 0]   # logits


class World(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encode = conv_encoder(2 * LATENT if kind == "stochastic" else LATENT)
        self.cell = nn.GRUCell(LATENT + 1, HIDDEN)
        self.prior = nn.Linear(HIDDEN, 2 * LATENT if kind == "stochastic" else LATENT)
        self.start = nn.Linear(LATENT, HIDDEN)
        self.reward = nn.Sequential(nn.Linear(LATENT, 64), nn.ELU(), nn.Linear(64, 1))
        if kind in ("deterministic", "stochastic"):
            self.decode = conv_decoder(LATENT)

    def posterior(self, two):
        """The latent of a pair of pictures: its mean (and log-std if stochastic)."""
        out = self.encode(two)
        return out.chunk(2, -1) if self.kind == "stochastic" else (out, None)

    def step(self, z, h, torque):
        """One step of the transition: the next hidden state and the next latent's mean
        (and log-std)."""
        h = self.cell(torch.cat([z, torque[:, None] / 2], 1), h)
        out = self.prior(h)
        if self.kind == "stochastic":
            mean, logstd = out.chunk(2, -1)
            return h, mean, logstd.clamp(-5, 2)
        return h, out, None

    def imagine(self, z, torques):
        """Latents along a sequence of torques (B, T), from the latent z: (B, T, LATENT)."""
        h, out = torch.tanh(self.start(z)), []
        for t in range(torques.shape[1]):
            h, z, _ = self.step(z, h, torques[:, t])
            out.append(z)
        return torch.stack(out, 1)

    def loss(self, pics, torques, rewards, generator):
        """pics (B, SPAN + 2, 32, 32), torques and rewards (B, SPAN + 1): the posterior of
        each pair of pictures, the transition rolled out from the first one, and the terms."""
        B, T = len(pics), SPAN + 1
        pairs = torch.stack([pics[:, t:t + 2] for t in range(T)], 1).flatten(0, 1)
        mean, logstd = self.posterior(pairs)
        mean = mean.view(B, T, -1)
        if self.kind == "stochastic":
            logstd = logstd.view(B, T, -1).clamp(-5, 2)
            noise = torch.randn(mean.shape, generator=generator)
            z = mean + logstd.exp() * noise
        else:
            z = mean
        h, prior_mean, prior_logstd = torch.tanh(self.start(z[:, 0])), [], []
        zt = z[:, 0]
        for t in range(1, T):
            h, m, s = self.step(zt, h, torques[:, t])
            prior_mean.append(m)
            prior_logstd.append(s)
            zt = m                                   # open loop: the model's own prediction
        prior_mean = torch.stack(prior_mean, 1)
        both = torch.cat([z, prior_mean], 1)                 # rewards from both latents
        if self.kind in ("latent", "variance"):              # the reward head learns, but
            both = both.detach()                             # does not shape the latents
        terms = {"reward": F.mse_loss(self.reward(both)[..., 0],
                                      torch.cat([rewards, rewards[:, 1:]], 1) / 10)}
        target = pics[:, 2:T + 1]
        if self.kind == "deterministic":
            terms["picture"] = F.binary_cross_entropy_with_logits(
                self.decode(z.flatten(0, 1)).view(B, T, 32, 32), pics[:, 1:T + 1]) * 1024
            terms["prediction"] = F.binary_cross_entropy_with_logits(
                self.decode(prior_mean.flatten(0, 1)).view(B, T - 1, 32, 32), target) * 1024
        elif self.kind == "stochastic":
            prior_logstd = torch.stack(prior_logstd, 1)
            terms["picture"] = F.binary_cross_entropy_with_logits(
                self.decode(z.flatten(0, 1)).view(B, T, 32, 32), pics[:, 1:T + 1]) * 1024
            terms["prediction"] = F.binary_cross_entropy_with_logits(
                self.decode(prior_mean.flatten(0, 1)).view(B, T - 1, 32, 32), target) * 1024
            q_mean, q_logstd = mean[:, 1:], logstd[:, 1:]
            kl = (prior_logstd - q_logstd + (q_logstd.exp() ** 2 + (q_mean - prior_mean) ** 2)
                  / (2 * prior_logstd.exp() ** 2) - 0.5)
            terms["kl"] = kl.sum(-1).mean().clamp(min=1.0)      # free nats: none below 1
        else:
            terms["prediction"] = F.mse_loss(prior_mean, z[:, 1:].detach()) * LATENT
            if self.kind == "variance":
                spread = z.flatten(0, 1).std(0)
                terms["variance"] = F.relu(1 - spread).mean() * 10
        return terms


def _record(settings):
    episodes = pendpix.record(distract=settings["distract"])
    episodes = {k: episodes[k] for k in ("pictures", "torques", "rewards")}
    for r in range(settings["rounds"]):                     # the planner's own episodes
        world = trained_world("stochastic", settings["distract"], r)
        more = plan.collect(world, n=20, seed=1000 + r, distract=settings["distract"])
        episodes = {k: np.concatenate([episodes[k], more[k]]) for k in more}
    return episodes


def data(distract=False, rounds=0):
    if rounds == 0:
        return pendpix.record(distract=distract)
    settings = {"data": True, "distract": distract, "rounds": rounds}
    stem = "vrs-wmdata-" + fingerprint(Path(__file__), Path(pendpix.__file__),
                                       sorted(settings.items()))
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)],
                       outputs=(".npz",))
    with np.load(cache / f"{stem}.npz") as f:
        return {k: f[k] for k in f.files}


def windows(episodes, generator, n=16):
    """n random windows of SPAN + 2 pictures and SPAN + 1 torques and rewards."""
    E, L = episodes["torques"].shape
    e = torch.randint(0, E, (n,), generator=generator)
    t = torch.randint(0, L - SPAN - 1, (n,), generator=generator)
    span = t[:, None] + torch.arange(SPAN + 2)
    pics = torch.as_tensor(episodes["pictures"])[e[:, None], span]
    acts = torch.as_tensor(episodes["torques"])[e[:, None], span[:, :-1]]
    rews = torch.as_tensor(episodes["rewards"])[e[:, None], span[:, :-1] + 1]
    return pics, acts, rews


def _stem(name, settings):
    key = fingerprint(Path(__file__), Path(pendpix.__file__), Path(rl_control.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-wm-{name}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    episodes = data(settings.get("distract", False), settings.get("rounds", 0))
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    if settings["kind"] == "pixels":
        model = Pixels()
    else:
        model = World(settings["kind"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(settings["steps"]):
        if settings["kind"] == "pixels":
            pics, acts, _ = windows(episodes, g, 64)
            loss = F.binary_cross_entropy_with_logits(model(pics[:, :2], acts[:, 1]),
                                                      pics[:, 2]) * 1024
            terms = {"picture": loss}
        else:
            terms = model.loss(*windows(episodes, g), g)
            loss = sum(terms.values())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        history.append({k: v.item() for k, v in terms.items()})
    last = history[-200:]
    report = {"settings": settings, "seconds": time.perf_counter() - begin,
              "terms": {k: float(np.mean([h[k] for h in last])) for k in last[-1]}}
    stem = _stem(settings["kind"], settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json(report, cache_dir() / f"{stem}.json")


def _load(model, settings):
    stem = _stem(settings["kind"], settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return model.eval()


def trained_pixels(steps=3000):
    return _load(Pixels(), {"kind": "pixels", "steps": steps})


def trained_world(kind, distract=False, rounds=0, steps=3000):
    settings = {"kind": kind, "distract": distract, "rounds": rounds, "steps": steps}
    return _load(World(kind), settings)


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    if "data" in job:
        out = _record(job)
        target = cache_dir() / ("vrs-wmdata-" + fingerprint(
            Path(__file__), Path(pendpix.__file__), sorted(job.items())) + ".npz")
        tmp = target.with_name(f"{target.stem}.tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(target)
    else:
        _train(job)
