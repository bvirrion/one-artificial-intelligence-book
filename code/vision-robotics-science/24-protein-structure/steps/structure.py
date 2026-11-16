"""Ch. 24, from a distogram to a structure, and a confidence for each residue.

    coordinates(dist, spread, seed=0, start="mds") -> (L, 3), by gradient descent from
        classical scaling ("mds"), a straight line ("line") or a random cloud ("random")
    predict(model, residue, pair, seed=0, start="mds") -> dict: logits, contact, pos, h, spread
    Head(): per-residue vector and spread to a predicted lDDT, 0-100
    head() -> the head trained on the 50 calibration families at depth 1,000 (cached)
"""
import json
import sys
from pathlib import Path

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold  # noqa: E402
import protein  # noqa: E402
from fold import contact_prob, dataset, expected, trained  # noqa: E402

SOURCES = (Path(__file__), Path(fold.__file__), Path(protein.__file__))


def coordinates(dist, spread, seed=0, start="mds", steps=1500):
    """Points whose distances match the predicted ones, each pair weighted by 1 / (1 + its
    spread^2), neighbours along the chain held at 3.8 A; by Adam. The start: classical
    scaling, the top three eigenvectors of the centred squared distances ("mds"); a
    straight line with a 0.1 A jitter ("line"); or a random cloud."""
    dist, spread = torch.as_tensor(dist), torch.as_tensor(spread)
    length = len(dist)
    g = torch.Generator().manual_seed(seed)
    if start == "mds":                                      # classical scaling
        centre = torch.eye(length) - 1 / length
        gram = -0.5 * centre @ dist ** 2 @ centre
        value, vector = torch.linalg.eigh(gram)
        x = vector[:, -3:] * value[-3:].clamp(min=0).sqrt()
    elif start == "line":
        x = torch.zeros(length, 3)
        x[:, 0] = protein.BOND * torch.arange(length)
        x = x + 0.1 * torch.randn(length, 3, generator=g)
    else:
        x = 10 * torch.randn(length, 3, generator=g)
    x.requires_grad_(True)
    w = 1 / (1 + spread ** 2)
    k = torch.arange(length - 1)
    dist, w = dist.clone(), w.clone()
    dist[k, k + 1] = dist[k + 1, k] = protein.BOND
    w[k, k + 1] = w[k + 1, k] = 10.0
    i, j = torch.triu_indices(length, length, 1)
    opt = torch.optim.Adam([x], lr=0.2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        d = (x[i] - x[j]).norm(dim=-1)
        loss = (w[i, j] * (d - dist[i, j]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return x.detach().numpy()


def predict(model, residue, pair, seed=0, start="mds"):
    """Distogram, contact probabilities, coordinates and the residues' vectors for one
    example."""
    with torch.no_grad():
        logits, h = model(torch.as_tensor(residue)[None], torch.as_tensor(pair)[None])
    dist, spread = expected(logits[0])
    pos = coordinates(dist, spread, seed=seed, start=start)
    return {"logits": logits[0], "contact": contact_prob(logits[0]).numpy(), "pos": pos,
            "h": h[0], "spread": spread}


class Head(nn.Module):
    """Per residue: its vector from the folder and the mean spread of its predicted
    distances, to a predicted lDDT between 0 and 100."""

    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, h, spread):
        x = torch.cat([h, spread.mean(-1, keepdim=True)], -1)
        return 100 * torch.sigmoid(self.net(x))[..., 0]


def _fit_head(settings):
    torch.set_num_threads(1)
    model, data = trained(), dataset("calib")
    hs, spreads, targets = [], [], []
    for k in range(len(data["family"])):
        out = predict(model, data["residue"][k], data["pair"][k])
        true = protein.Family(int(data["family"][k])).pos
        hs.append(out["h"])
        spreads.append(out["spread"])
        targets.append(torch.tensor(100 * protein.lddt(out["pos"], true), dtype=torch.float32))
    h, spread, target = torch.stack(hs), torch.stack(spreads), torch.stack(targets)
    torch.manual_seed(0)
    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(settings["steps"]):
        loss = ((head(h, spread) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    stem = _head_stem(settings)
    atomic_save(head.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"loss": float(loss)}, cache_dir() / f"{stem}.json")


def _head_stem(settings):
    return "vrs-foldhead-" + fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)


def head(steps=2000):
    settings = {"steps": steps}
    stem = _head_stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    h = Head()
    h.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return h.eval()


if __name__ == "__main__":
    _fit_head(json.loads(sys.argv[1]))
