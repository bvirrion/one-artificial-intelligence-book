"""Ch. 21's policy from demonstrations: ch. 17's diffusion policy, a small CNN with a spatial
softmax over the picture and the joints' angles and speeds, giving chunks of 8 hand
velocities. Its demonstrations come from the controller, run with noise on what it does so
that they cover more than its own path; their labels are what it meant to do.

    demos(n=300, seed=0, shift=0.0) -> images, joints, actions, episodes (a row per decision);
        shift > 0 moves each episode's camera by a uniform amount in [-shift, shift]
    dagger(rounds) -> the rows the policy visited in `rounds` rounds, labelled by the
        controller
    trained(shift=0.0, dagger=0, steps=12000) -> Policy (cached)
    Policy.chunk(images, joints, generator) -> (B, 8, 2) hand velocities in m/s
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import arm_contact, denoisers, diffusion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cell  # noqa: E402
import controller  # noqa: E402

HORIZON, EXECUTE, T, AFTER = 8, 4, 50, 10      # chunk; actions used per query; noise levels
JOINTS = (np.array([0.0, -1.5, 0.0, 0.0], np.float32),      # centre and scale of the joints
          np.array([0.6, 0.6, 1.0, 1.0], np.float32))
SOURCES = (Path(__file__), Path(cell.__file__), Path(controller.__file__),
           Path(arm_contact.__file__))


def record(cells, act, label):
    """Run the cells in lockstep: `act` chooses what is done, `label` what is recorded.
    Each episode is kept until AFTER decisions past its first success. The rows come back
    grouped by episode, in time order within each, since `chunks` reads an episode's next
    decisions from the rows that follow."""
    rows, done = [[], [], [], []], np.full(len(cells), cell.STEPS)
    for k in range(cell.STEPS):
        live = [i for i in range(len(cells)) if k <= done[i] + AFTER]
        if not live:
            break
        obs = [cells[i].observe() for i in live]
        labels, actions = label(live), act(live, obs)
        for j, i in enumerate(live):
            for row, part in zip(rows, (obs[j][0], obs[j][1], labels[j], i), strict=True):
                row.append(part)
            cells[i].act(actions[j])
            if done[i] == cell.STEPS and cells[i].success():
                done[i] = k
    order = np.argsort(np.array(rows[3]), kind="stable")    # lockstep interleaves them
    return [np.array(r)[order] for r in rows]


def _demos(settings):
    rng = np.random.default_rng(settings["seed"])
    n, shift = settings["n"], settings["shift"]
    starts = [cell.Start(100_000 * (settings["seed"] + 1) + k) for k in range(n)]
    cells = [cell.Cell(s, shift=rng.uniform(-shift, shift) if shift else 0.0) for s in starts]
    expert, noise = controller.Controller(n), {}

    def label(live):
        clean = expert.act(np.stack([c.state() for c in cells]))[live]
        noise.update({i: clean[j] + rng.normal(0, 0.1, 2) for j, i in enumerate(live)})
        return clean

    return record(cells, lambda live, obs: [noise[i] for i in live], label)


def _dagger(settings):
    """Each round: the policy trained so far drives 100 new starts; the controller, kept in
    step with the same cells, labels every decision it visits."""
    rounds, rows = settings["rounds"], None
    for r in range(rounds):
        pol, g = trained(dagger=r), torch.Generator().manual_seed(r)
        starts = [cell.Start(500_000 + 1000 * r + k) for k in range(100)]
        cells, expert, queue = [cell.Cell(s) for s in starts], controller.Controller(100), {}

        def act(live, obs, pol=pol, g=g, queue=queue):
            ask = [i for i in live if not queue.get(i)]
            if ask:
                where = [live.index(i) for i in ask]
                chunks = pol.chunk(np.stack([obs[j][0] for j in where]),
                                   np.stack([obs[j][1] for j in where]), g)
                for i, c in zip(ask, chunks, strict=True):
                    queue[i] = list(c[:EXECUTE])
            return [queue[i].pop(0) for i in live]

        def label(live, cells=cells, expert=expert):
            states = np.stack([c.state() for c in cells])
            return expert.act(states)[live]

        part = record(cells, act, label)
        part[3] = part[3] + 1000 * (r + 1)
        rows = part if rows is None else [np.concatenate([a, b]) for a, b in zip(rows, part,
                                                                                 strict=True)]
    return rows


def _rows(kind, settings):
    stem = f"vrs-cell{kind}-" + fingerprint(*SOURCES, sorted(settings.items()))
    cache = cached_run(stem, [sys.executable, __file__, json.dumps({kind: settings})],
                       outputs=(".pt",))
    rows = torch.load(cache / f"{stem}.pt", weights_only=True)
    return [rows[k].numpy() for k in ("images", "joints", "actions", "episodes")]


def demos(n=300, seed=0, shift=0.0):
    return _rows("demos", {"n": n, "seed": seed, "shift": shift})


def dagger(rounds):
    return _rows("dagger", {"rounds": rounds})


def chunks(actions, episodes):
    """For each decision, its next HORIZON actions in its episode (the last repeated)."""
    out = np.empty((len(actions), HORIZON, 2), np.float32)
    for i in range(len(actions)):
        same = np.flatnonzero(episodes[i:i + HORIZON] == episodes[i])[-1]
        out[i] = actions[[i + min(h, same) for h in range(HORIZON)]]
    return out


class Encoder(nn.Module):
    """Ch. 17's encoder: three convolutions and a spatial softmax, 32 keypoints, with the
    joints' angles and speeds appended."""

    def __init__(self, features=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
                                  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1, 1))
        grid = torch.linspace(-1, 1, 16)
        self.register_buffer("gx", grid.repeat(16))
        self.register_buffer("gy", grid.repeat_interleave(16))
        self.out = nn.Sequential(nn.Linear(64 + 4, features), nn.ReLU())

    def forward(self, images, joints):
        h = self.conv(images.float() / 255).flatten(2)
        p = h.softmax(-1)
        keys = torch.cat([p @ self.gx, p @ self.gy], 1)
        scaled = (joints - torch.tensor(JOINTS[0])) / torch.tensor(JOINTS[1])
        return self.out(torch.cat([keys, scaled], 1))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.net = denoisers.MLPDenoiser(2 * HORIZON, width=256, depth=3, cond_dim=128)
        self.schedule = diffusion.cosine_schedule(T)

    def loss(self, images, joints, target, generator):
        f = self.encoder(images, joints)
        y = target.flatten(1) / cell.SPEED
        return diffusion.diffusion_loss(self.net, self.schedule, y, generator, cond=f)

    def chunk(self, images, joints, generator):
        with torch.no_grad():
            f = self.encoder(torch.as_tensor(images), torch.as_tensor(joints))
            y = diffusion.ddpm_sample(self.net, self.schedule, (len(f), 2 * HORIZON),
                                      generator, cond=f)
        return (y.clamp(-1.5, 1.5) * cell.SPEED).reshape(len(f), HORIZON, 2).numpy()


def _stem(settings):
    key = fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)
    return f"vrs-cellpolicy-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    parts = [demos(shift=settings["shift"])]
    if settings["dagger"]:
        parts.append(dagger(settings["dagger"]))
    images, joints, actions, episodes = (np.concatenate(r) for r in zip(*parts, strict=True))
    target = torch.tensor(chunks(actions, episodes))
    images, joints = torch.tensor(images), torch.tensor(joints)
    torch.manual_seed(0)
    pol, g = Policy(), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    losses = []
    for _ in range(settings["steps"]):
        i = torch.randint(0, len(images), (64,), generator=g)
        loss = pol.loss(images[i], joints[i], target[i], g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    report = {"settings": settings, "seconds": time.perf_counter() - begin,
              "loss": float(np.mean(losses[-200:])), "rows": len(images)}
    atomic_save(pol.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(shift=0.0, dagger=0, steps=12000):
    settings = {"shift": shift, "dagger": dagger, "steps": steps}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    pol = Policy()
    pol.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    pol.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return pol.eval()


def _save_rows(job):
    kind, settings = next(iter(job.items()))
    rows = _demos(settings) if kind == "demos" else _dagger(settings)
    stem = f"vrs-cell{kind}-" + fingerprint(*SOURCES, sorted(settings.items()))
    names = ("images", "joints", "actions", "episodes")
    atomic_save({k: torch.from_numpy(np.ascontiguousarray(r))
                 for k, r in zip(names, rows, strict=True)}, cache_dir() / f"{stem}.pt")


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    _train(job) if "steps" in job else _save_rows(job)       # rows: {"demos": {...}}
