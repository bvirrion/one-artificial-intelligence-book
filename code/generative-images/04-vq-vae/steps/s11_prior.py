import sys
from pathlib import Path

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s05_train import fashion
from s10_compare import variants
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve()


class MaskedConv2d(nn.Conv2d):
    """Chapter 2's mask: A hides the centre and everything after it, B only what follows."""

    def __init__(self, cin, cout, k, mask_type):
        super().__init__(cin, cout, k, padding=k // 2)
        mask = torch.ones_like(self.weight)
        mask[:, :, k // 2, k // 2 + (mask_type == "B"):] = 0
        mask[:, :, k // 2 + 1:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class CodePrior(nn.Module):
    """A PixelCNN over a 7x7 grid of codes: logits over 512 codes at every position."""

    def __init__(self, codes=512, width=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(codes, width)
        layers = [MaskedConv2d(width, width, 5, "A"), nn.ReLU()]
        for _ in range(4):
            layers += [MaskedConv2d(width, width, 3, "B"), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Conv2d(width, codes, 1))

    def forward(self, idx):
        return self.net(self.embed(idx).permute(0, 3, 1, 2))

    def bits(self, idx):
        """Mean negative log-likelihood per code, in bits."""
        return F.cross_entropy(self(idx), idx) / torch.log(torch.tensor(2.0))


def code_grids(model, x, batch=500):
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch])[1] for i in range(0, len(x), batch)])


def train_prior(grids, steps=3000, seed=0):
    prior, g = CodePrior(), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(prior.parameters(), lr=1e-3)
    for _ in range(steps):
        loss = prior.bits(grids[torch.randint(len(grids), (64,), generator=g)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return prior


STEM = "gi04-prior-" + fingerprint(*sorted(HERE.parent.glob("s0*.py")), HERE.parent / "s10_compare.py",
                                    HERE)


def trained_prior():
    """The reset VQ-VAE and the prior over its codes, trained once."""
    model = variants()["dead-code reset"][0]
    cache = cached_run(STEM, [sys.executable, str(HERE), "--train", str(cache_dir())])
    prior = CodePrior()
    prior.load_state_dict(torch.load(cache / f"{STEM}.pt"))
    return model, prior.eval()


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    model = variants()["dead-code reset"][0]
    prior = train_prior(code_grids(model, fashion()[0]))
    atomic_save(prior.state_dict(), Path(sys.argv[2]) / f"{STEM}.pt")
    atomic_json({}, Path(sys.argv[2]) / f"{STEM}.json")
elif __name__ == "__main__":
    model, prior = trained_prior()
    tx, vx = fashion()
    test = code_grids(model, vx)
    p = torch.bincount(code_grids(model, tx).flatten(), minlength=512).float() + 1
    p = p / p.sum()
    with torch.no_grad():
        print(f"bits per code on test grids: uniform 9.00, code frequencies"
              f" {-(p[test].log2()).mean():.2f}, PixelCNN prior {prior.bits(test):.2f}")
