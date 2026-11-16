"""Ch. 23's three models of a molecule's energy, from its atoms' types (B, 8) and positions
(B, 8, 3), and their training.

    MLP(): the 24 coordinates and the 8 one-hot types, flattened, through an MLP
    DistanceNet(layers=3, mirror=False, raw=False): messages from every other atom's state
        and the distance to it, as 16 radial features (raw=True: the squared distance, one
        number); the energy a sum over atoms (invariant by construction); mirror=True adds
        each atom's signed volume with atoms 0, 1 and 2, a feature that a mirror turns over
    EGNN(layers=3, leak=False): Satorras, Hoogeboom and Welling's layer; positions are
        updated along the differences x_i - x_j; leak=True feeds the first layer each
        atom's absolute position, the bug of s11
    forces(model, types, pos) -> minus the gradient of the predicted energy
    train(kind, n, augment=False, steps=3000, seed=0, rotations=None, force_weight=0.0,
        **options) -> model (cached), on n conformers from mol3d.sample(n, 0), energies
        standardised; augment: a fresh random rotation per molecule; rotations=4 or 24: one of
        the quarter turns about z, or of the cube's 24 rotations; force_weight: forces in the
        loss too; options go to the model
"""
import itertools
import json
import sys
import time
from pathlib import Path

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mol3d  # noqa: E402

N, WIDTH = mol3d.ATOMS, 64


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=False):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])


def radial(d, k=16, top=6.0):
    """Distances as k Gaussian bumps from 0 to `top` angstroms."""
    centres = torch.linspace(0, top, k)
    return torch.exp(-((d[..., None] - centres) ** 2) / (2 * (top / k) ** 2))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(N * 3 + N * 3, 128, 128, 1)

    def forward(self, types, pos):
        onehot = nn.functional.one_hot(types, 3).float()
        return self.net(torch.cat([pos.flatten(1), onehot.flatten(1)], 1))[:, 0]


OTHERS = ~torch.eye(N, dtype=torch.bool)                 # every pair i != j


def signed_volume(pos):
    """((x_1 - x_0) x (x_2 - x_0)) . (x_i - x_0) for every atom i: unchanged by a rotation,
    negated by a mirror."""
    a, b = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
    return ((pos - pos[:, :1]) * torch.linalg.cross(a, b)[:, None]).sum(-1)


class DistanceNet(nn.Module):
    def __init__(self, layers=3, mirror=False, raw=False):
        super().__init__()
        self.mirror, self.raw = mirror, raw
        self.embed = nn.Embedding(3, WIDTH)
        self.volume = nn.Linear(1, WIDTH)                           # used only with mirror
        pair = 1 if raw else 16
        self.msg = nn.ModuleList(mlp(2 * WIDTH + pair, WIDTH, WIDTH) for _ in range(layers))
        self.upd = nn.ModuleList(mlp(2 * WIDTH, WIDTH, WIDTH) for _ in range(layers))
        self.out = mlp(WIDTH, WIDTH, 1)

    def forward(self, types, pos):
        h = self.embed(types)                                       # (B, N, W)
        if self.mirror:
            h = h + self.volume(signed_volume(pos)[..., None])
        d = (pos[:, :, None] - pos[:, None]).norm(dim=-1)
        rbf = d[..., None] ** 2 if self.raw else radial(d)          # (B, N, N, 16)
        for msg, upd in zip(self.msg, self.upd, strict=True):
            pair = torch.cat([h[:, :, None].expand(-1, -1, N, -1),
                              h[:, None].expand(-1, N, -1, -1), rbf], -1)
            m = (msg(pair) * OTHERS[..., None]).sum(2)              # from every j to i
            h = h + upd(torch.cat([h, m], -1))
        return self.out(h).sum((1, 2))


class EGNN(nn.Module):
    def __init__(self, layers=3, leak=False):
        super().__init__()
        self.leak = leak
        self.embed = nn.Embedding(3, WIDTH)
        self.first = nn.Linear(3, WIDTH)                            # used only by the bug
        self.phi_e = nn.ModuleList(mlp(2 * WIDTH + 1, WIDTH, WIDTH) for _ in range(layers))
        self.phi_x = nn.ModuleList(mlp(WIDTH, WIDTH, 1) for _ in range(layers))
        self.phi_h = nn.ModuleList(mlp(2 * WIDTH, WIDTH, WIDTH) for _ in range(layers))
        self.out = mlp(WIDTH, WIDTH, 1)

    def layer(self, k, h, x):
        diff = x[:, :, None] - x[:, None]                           # x_i - x_j: (B, N, N, 3)
        d2 = (diff ** 2).sum(-1, keepdim=True)
        pair = torch.cat([h[:, :, None].expand(-1, -1, N, -1),
                          h[:, None].expand(-1, N, -1, -1), d2], -1)
        m = self.phi_e[k](pair) * OTHERS[..., None]                 # m_ij
        x = x + (diff * self.phi_x[k](m)).sum(2) / (N - 1)          # along x_i - x_j
        h = h + self.phi_h[k](torch.cat([h, m.sum(2)], -1))
        return h, x

    def coordinates(self, types, pos):
        h, x = self.embed(types), pos
        if self.leak:
            h = h + self.first(pos)                                 # the absolute position
        for k in range(len(self.phi_e)):
            h, x = self.layer(k, h, x)
        return h, x

    def forward(self, types, pos):
        return self.out(self.coordinates(types, pos)[0]).sum((1, 2))


KINDS = {"mlp": MLP, "distance": DistanceNet, "egnn": EGNN}
SOURCES = (Path(__file__), Path(mol3d.__file__))


def fixed_rotations(k):
    """The 4 quarter turns about z, or the 24 rotations of a cube: signed permutation
    matrices of determinant +1."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = torch.zeros(3, 3)
            m[range(3), perm] = torch.tensor(signs)
            if torch.det(m) > 0:
                mats.append(m)
    if k == 24:
        return torch.stack(mats)
    turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return torch.stack([torch.linalg.matrix_power(turn, j) for j in range(k)])


def forces(model, types, pos):
    pos = pos.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(model(types, pos).sum(), pos)
    return -grad


def _fit(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    types, pos, energy, forces = mol3d.sample(settings["n"], 0)
    mean, std = float(energy.mean()), float(energy.std())
    options = settings.get("options", {})
    torch.manual_seed(settings["seed"])
    model, g = KINDS[settings["kind"]](**options), torch.Generator().manual_seed(settings["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["steps"])
    turns = fixed_rotations(settings["rotations"]) if settings["rotations"] else None
    for _ in range(settings["steps"]):
        i = torch.randint(0, len(types), (32,), generator=g)
        p, f = pos[i], forces[i]
        if settings["augment"]:                                     # a random rotation each
            q, r = torch.linalg.qr(torch.randn(len(i), 3, 3, generator=g))
            q = q * torch.sign(torch.diagonal(r, dim1=1, dim2=2))[:, None]
            q[torch.det(q) < 0, :, 0] *= -1
        elif turns is not None:                                     # one of a fixed few
            q = turns[torch.randint(0, len(turns), (len(i),), generator=g)]
        if settings["augment"] or turns is not None:
            p, f = p @ q.transpose(1, 2), f @ q.transpose(1, 2)
        p = p.requires_grad_(settings["force_weight"] > 0)
        out = model(types[i], p)
        loss = ((out - (energy[i] - mean) / std) ** 2).mean()
        if settings["force_weight"] > 0:                            # F = -std dE/dx
            (grad,) = torch.autograd.grad(out.sum(), p, create_graph=True)
            loss = loss + settings["force_weight"] * ((-grad - f / std) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    stem = _stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"mean": mean, "std": std, "seconds": time.perf_counter() - begin},
                cache_dir() / f"{stem}.json")


def _stem(settings):
    return "vrs-equi-" + fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)


class Trained(nn.Module):
    """A trained model with its standardisation undone: energies in the data's units."""

    def __init__(self, model, mean, std, seconds):
        super().__init__()
        self.model, self.mean, self.std, self.seconds = model, mean, std, seconds

    def forward(self, types, pos):
        return self.model(types, pos) * self.std + self.mean


def train(kind, n, augment=False, steps=3000, seed=0, rotations=None, force_weight=0.0,
          **options):
    settings = {"kind": kind, "n": n, "augment": augment, "steps": steps, "seed": seed,
                "rotations": rotations, "force_weight": force_weight, "options": options}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = KINDS[kind](**options)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return Trained(model.eval(), report["mean"], report["std"], report["seconds"]).eval()


if __name__ == "__main__":
    _fit(json.loads(sys.argv[1]))
