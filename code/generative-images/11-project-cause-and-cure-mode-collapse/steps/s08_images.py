import sys
from pathlib import Path

import torch
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from torch import nn
from torch.nn.functional import logsigmoid

HERE, Z = Path(__file__).resolve(), 32


def image_gan(steps=3000, n=64, seed=0):
    """A perceptron GAN on Fashion-MNIST, non-saturating, trained once and cached."""
    torch.manual_seed(seed)
    G = nn.Sequential(nn.Linear(Z, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                      nn.Linear(256, 784), nn.Sigmoid())
    stem = "gi11-gan-" + fingerprint(HERE, steps, n, seed)
    if sys.argv[1:2] == ["--train"]:
        D = nn.Sequential(nn.Linear(784, 256), nn.LeakyReLU(0.2), nn.Linear(256, 256),
                          nn.LeakyReLU(0.2), nn.Linear(256, 1))
        opt_g, opt_d = (torch.optim.Adam(m.parameters(), 2e-4, betas=(0.5, 0.999))
                        for m in (G, D))
        x, g = load_fashion()[0].flatten(1), torch.Generator().manual_seed(seed)
        for _ in range(steps):
            real = x[torch.randint(len(x), (n,), generator=g)]
            fake = G(torch.randn(n, Z, generator=g))
            opt_d.zero_grad()
            (-logsigmoid(D(real)).mean() - logsigmoid(-D(fake.detach())).mean()).backward()
            opt_d.step()
            opt_g.zero_grad()
            (-logsigmoid(D(fake)).mean()).backward()
            opt_g.step()
        atomic_save(G.state_dict(), Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir())]
    cache = cached_run(stem, command, outputs=(".pt",))
    G.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return G.eval()


def class_audit(x, clf, sure=0.9, min_share=0.25):
    """Classes holding min_share of a tenth of the samples among the sure votes."""
    conf, cls = clf.probs(x).max(1)
    counts = torch.bincount(cls[conf > sure], minlength=10)
    recovered = int((counts >= min_share * len(x) / 10).sum())
    return recovered, float((conf > sure).float().mean()), counts


def models(n=2000):
    G, vae, g = image_gan(), fashion_vae(beta=1.0), torch.Generator().manual_seed(9)
    with torch.no_grad():
        gan = G(torch.randn(n, Z, generator=g)).view(-1, 1, 28, 28)
        vae = vae.generate(n, g, 28).clamp(0, 1)
    return {"test images": load_fashion()[2][:n], "VAE, chapter 6": vae, "GAN": gan}


if __name__ == "__main__":
    clf = fashion_classifier()
    for name, x in models().items():
        classes, share, counts = class_audit(x, clf)
        print(f"{name:14s} classes {classes:2d} of 10, sure {share:.3f};",
              "per class", " ".join(map(str, counts.tolist())))
