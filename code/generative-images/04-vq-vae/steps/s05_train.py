import json
import sys
import time
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s04_losses import vq_terms
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve()
STEPS, CODES, DIM = 3000, 512, 16


def fashion(n_train=20000, n_test=2000):
    """Fashion-MNIST as (N, 1, 28, 28) grey values in [0, 1]."""
    tx, _, vx, _ = load_fashion()
    return tx[:n_train].view(-1, 1, 28, 28), vx[:n_test].view(-1, 1, 28, 28)


class VQVAE(nn.Module):
    """28x28 image -> a 7x7 grid of codes from a codebook of 512 -> 28x28 image."""

    def __init__(self, codes=CODES, dim=DIM, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1),
                                 nn.ReLU(), nn.Conv2d(64, dim, 1))
        self.dec = nn.Sequential(nn.Conv2d(dim, 64, 3, 1, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 1, 4, 2, 1))
        self.codebook = nn.Parameter(torch.empty(codes, dim).uniform_(-1 / codes, 1 / codes))

    def vectors(self, x):
        """Encoder outputs as rows of DIM numbers, 49 per image."""
        return self.enc(x).permute(0, 2, 3, 1).reshape(-1, self.codebook.shape[1])

    def forward(self, x):
        st, idx, codebook_loss, commitment = vq_terms(self.vectors(x), self.codebook)
        grid = st.view(len(x), 7, 7, -1).permute(0, 3, 1, 2)
        return torch.sigmoid(self.dec(grid)), idx.view(len(x), 7, 7), codebook_loss, commitment

    def decode(self, idx):
        return torch.sigmoid(self.dec(self.codebook[idx].permute(0, 3, 1, 2)))


def train(model, x, steps=STEPS, beta=0.25, codebook_term=True, every=None, seed=0):
    """Adam on the three terms; every(model, step, batch) runs after each step if given."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    log, start = {"steps": []}, time.perf_counter()
    for step in range(1, steps + 1):
        xb = x[torch.randint(len(x), (64,), generator=g)]
        out, idx, codebook_loss, commitment = model(xb)
        rec = F.mse_loss(out, xb)
        loss = rec + codebook_term * codebook_loss + beta * commitment
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every is not None:
            every(model, step, xb)
        if step % 500 == 0:
            log["steps"].append([step, rec.item(), len(idx.unique())])
    log["seconds"] = time.perf_counter() - start
    return model, log


def stem(file, tag):
    return f"gi04-{tag}-" + fingerprint(Path(file).resolve(), HERE, STEPS)


def save(file, tag, model, log, out):
    atomic_save(model.state_dict(), out / f"{stem(file, tag)}.pt")
    atomic_json(log, out / f"{stem(file, tag)}.json")


def trained(file=HERE, tag="plain"):
    """The model a step file trains with `--train tag`, run once and then loaded."""
    s = stem(file, tag)
    cache = cached_run(s, [sys.executable, str(file), "--train", tag, str(cache_dir())])
    model = VQVAE()
    model.load_state_dict(torch.load(cache / f"{s}.pt"))
    return model.eval(), json.loads((cache / f"{s}.json").read_text())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    save(HERE, "plain", *train(VQVAE(), fashion()[0]), Path(sys.argv[3]))
elif __name__ == "__main__":
    model, log = trained()
    print("step  training error  codes in the batch")
    for step, rec, used in log["steps"]:
        print(f"{step:4d}  {rec:14.4f}  {used:5d}")
    x = fashion()[1]
    with torch.no_grad():
        print(f"test error {F.mse_loss(model(x)[0], x):.4f}")
