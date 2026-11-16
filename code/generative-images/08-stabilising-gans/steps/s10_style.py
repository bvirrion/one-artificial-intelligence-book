import json
import sys
from pathlib import Path

import torch
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s07_r1 import nonsat_d, nonsat_g, update
from torch import nn
from torch.nn import functional as F

HERE, STEPS, Z, W = Path(__file__).resolve(), 4000, 64, 64


class Modulation(nn.Module):
    """Normalise each channel of each image, then scale and shift it by the style."""

    def __init__(self, channels):
        super().__init__()
        self.affine = nn.Linear(W, 2 * channels)

    def forward(self, x, w):
        scale, shift = self.affine(w)[:, :, None, None].chunk(2, 1)
        return (1 + scale) * F.instance_norm(x) + shift


class StyleGenerator(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.mapping = nn.Sequential(*[m for _ in range(4) for m in (nn.Linear(W, W),
                                                                    nn.LeakyReLU(0.2))])
        self.const = nn.Parameter(torch.randn(1, 32, 7, 7))
        sizes = [(32, 32), (32, 16), (16, 8)]  # at 7 x 7, 14 x 14, 28 x 28
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in sizes)
        self.styles = nn.ModuleList(Modulation(b) for _, b in sizes)
        self.out = nn.Conv2d(8, 1, 1)

    def synthesise(self, ws):
        """One style vector per layer: ws is a list of three (n, W) tensors."""
        x = self.const.expand(len(ws[0]), -1, -1, -1)
        for i, (conv, style, w) in enumerate(zip(self.convs, self.styles, ws, strict=True)):
            x = F.interpolate(x, scale_factor=2) if i else x
            x = F.leaky_relu(style(conv(x), w), 0.2)
        return torch.sigmoid(self.out(x))

    def forward(self, z):
        w = self.mapping(z)
        return self.synthesise([w, w, w])


def discriminator(seed=1):
    """Chapter 7's DCGAN discriminator."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2),
                         nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
                         nn.Flatten(), nn.Linear(64 * 49, 1))


def styles(G, n, g):
    """Mixing regularisation: half the batches switch to a second code at layer 1 or 2."""
    w1 = G.mapping(torch.randn(n, Z, generator=g))
    if torch.rand(1, generator=g).item() < 0.5:
        return [w1, w1, w1]
    w2 = G.mapping(torch.randn(n, Z, generator=g))
    k = int(torch.randint(1, 3, (1,), generator=g))
    return [w1 if i < k else w2 for i in range(3)]


def train_style(out, gamma, seed=0):
    x, g = load_fashion()[0], torch.Generator().manual_seed(seed)
    G, D, d_loss, log = StyleGenerator(), discriminator(), nonsat_d(gamma), []
    opts = [torch.optim.Adam(m.parameters(), lr=2e-4, betas=(0.5, 0.999)) for m in (G, D)]
    for step in range(1, STEPS + 1):
        real = x[torch.randint(len(x), (64,), generator=g)]
        fake = G.synthesise(styles(G, 64, g))
        losses = [d_loss(D, real, fake.detach(), g)]
        update(opts[1], losses[0])
        losses.append(nonsat_g(D, fake))
        update(opts[0], losses[1])
        if step % 500 == 0:
            log.append([step, losses[0].item(), losses[1].item()])
    with torch.no_grad():
        w_avg = G.mapping(torch.randn(10000, Z, generator=g)).mean(0)
    atomic_save({"G": G.state_dict(), "w_avg": w_avg}, out / f"{stem(gamma)}.pt")
    atomic_json(log, out / f"{stem(gamma)}.json")


def stem(gamma):
    return f"gi08-style-{gamma}-" + fingerprint(HERE, HERE.with_name("s07_r1.py"), STEPS)


def trained(gamma=1.0):
    """(generator in eval mode, mean style vector, [step, D loss, G loss] every 500 steps)."""
    run = [sys.executable, str(HERE), "--train", str(cache_dir()), str(gamma)]
    cache = cached_run(stem(gamma), run)
    saved, G = torch.load(cache / f"{stem(gamma)}.pt"), StyleGenerator()
    G.load_state_dict(saved["G"])
    return G.eval(), saved["w_avg"], json.loads((cache / f"{stem(gamma)}.json").read_text())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    train_style(Path(sys.argv[2]), float(sys.argv[3]))
elif __name__ == "__main__":
    reader, test = fashion_classifier(), load_fashion()[2][:500]
    z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))
    for gamma in (0.0, 1.0):
        G, _, log = trained(gamma)
        with torch.no_grad():
            samples = G(z)
        probs = reader.probs(samples)
        classes = int((torch.bincount(probs.argmax(1), minlength=10) >= 5).sum())
        frechet = fid_from_features(reader.embed(test), reader.embed(samples))
        print(f"R1 weight {gamma}: D loss every 1,000 steps",
              " ".join(f"{d:.2f}" for _, d, _ in log[1::2]))
        print(f"  reader sure {(probs.max(1).values >= 0.9).float().mean():.3f},"
              f" classes found {classes}, Frechet {frechet:.2f}")
    print(f"generator {sum(p.numel() for p in G.parameters())} parameters,"
          f" {sum(p.numel() for p in G.mapping.parameters())} of them in the mapping network")
