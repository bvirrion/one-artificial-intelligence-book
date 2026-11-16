import json
import sys
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s01_1d import d_loss, g_loss
from torch import nn

HERE, STEPS, Z, W = Path(__file__).resolve(), 4000, 64, 32


def generator(kernel=4, seed=0):
    """z -> 64 x 7 x 7 -> two transposed convolutions of stride 2 -> 1 x 28 x 28 in [0, 1]."""
    torch.manual_seed(seed)
    up = dict(stride=2, padding=(kernel - 1) // 2, output_padding=kernel % 2)
    return nn.Sequential(nn.Linear(Z, 2 * W * 49), nn.Unflatten(1, (2 * W, 7, 7)),
                         nn.BatchNorm2d(2 * W), nn.ReLU(),
                         nn.ConvTranspose2d(2 * W, W, kernel, **up), nn.BatchNorm2d(W),
                         nn.ReLU(),
                         nn.ConvTranspose2d(W, 1, kernel, **up), nn.Sigmoid())


def discriminator(seed=1):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1, W, 4, 2, 1), nn.LeakyReLU(0.2),
                         nn.Conv2d(W, 2 * W, 4, 2, 1), nn.BatchNorm2d(2 * W),
                         nn.LeakyReLU(0.2),
                         nn.Flatten(), nn.Linear(2 * W * 49, 1))


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


def train_dcgan(out, seed=0):
    """Non-saturating game, Adam 2e-4; every 500 steps: losses and 500 samples of fixed z."""
    x, g = load_fashion()[0], torch.Generator().manual_seed(seed)
    G, D = generator(), discriminator()
    opts = [torch.optim.Adam(m.parameters(), lr=2e-4, betas=(0.5, 0.999)) for m in (G, D)]
    fixed, log, snaps = torch.randn(500, Z, generator=g), [], []
    for step in range(1, STEPS + 1):
        real = x[torch.randint(len(x), (64,), generator=g)]
        fake = G(torch.randn(64, Z, generator=g))
        losses = [update(opts[1], d_loss(D, real, fake.detach()))]
        losses.append(update(opts[0], g_loss(D, fake)))  # against the updated D
        if step % 500 == 0:
            G.eval()
            with torch.no_grad():
                snaps.append(G(fixed))
            G.train()
            log.append([step, losses[0].item(), losses[1].item()])
    name = stem()
    atomic_save({"G": G.state_dict(), "snaps": torch.stack(snaps)}, out / f"{name}.pt")
    atomic_json(log, out / f"{name}.json")


def stem():
    return "gi07-dcgan-" + fingerprint(HERE, HERE.with_name("s01_1d.py"), STEPS)


def trained():
    """(generator in eval mode, samples of fixed z every 500 steps, [step, D, G loss])."""
    cache = cached_run(stem(), [sys.executable, str(HERE), "--train", str(cache_dir())])
    saved = torch.load(cache / f"{stem()}.pt")
    G = generator()
    G.load_state_dict(saved["G"])
    return G.eval(), saved["snaps"], json.loads((cache / f"{stem()}.json").read_text())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    train_dcgan(Path(sys.argv[2]))
elif __name__ == "__main__":
    G, snaps, log = trained()
    print(f"generator {sum(p.numel() for p in G.parameters())} parameters,"
          f" discriminator {sum(p.numel() for p in discriminator().parameters())}")
    for (step, dl, gl), s in zip(log, snaps, strict=True):
        print(f"step {step:4d}: D loss {dl:.3f}, G loss {gl:.3f}, mean pixel {s.mean():.3f}")
