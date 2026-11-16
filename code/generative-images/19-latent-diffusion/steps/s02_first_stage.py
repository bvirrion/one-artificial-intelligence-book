import sys
from pathlib import Path

import torch
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from lab.runcache import ROOT, atomic_save, cache_dir, fingerprint

CH18 = Path(__file__).resolve().parents[2] / "18-project-from-points-to-small-images"
sys.path.append(str(CH18 / "steps"))  # chapter 18's loop, schedule and pixel model

BETA = 0.001  # a light KL weight: rebuilds as good as with none, latents of moderate size


def encode(vae, x, chunk=1000):
    with torch.no_grad():
        return torch.cat([vae.encode(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])


def decode(vae, z, chunk=1000):
    with torch.no_grad():
        parts = [vae.mean(vae.decode(z[i:i + chunk])) for i in range(0, len(z), chunk)]
    return torch.cat(parts)


def latents(beta=BETA):
    """The encoder means of the 60,000 training images, computed once and cached."""
    files = [ROOT / "code/lab" / f for f in ("vae.py", "genzoo.py")]
    path = cache_dir() / f"gi19-latents-{fingerprint(*files, beta)}.pt"
    if not path.exists():
        atomic_save(encode(fashion_vae(beta), load_fashion()[0]), path)
    return torch.load(path, weights_only=True)


if __name__ == "__main__":
    vae, x = fashion_vae(BETA), load_fashion()[2][:2000]
    z = latents()
    print(f"first stage: {sum(p.numel() for p in vae.parameters())} parameters;"
          f" {x[0].numel()} pixels -> {tuple(z.shape[1:])} = {z[0].numel()} latent numbers")
    reader = fashion_classifier()
    g = torch.Generator().manual_seed(0)
    prior = decode(vae, torch.randn(1000, *z.shape[1:], generator=g))
    for name, images in (("test images", x), ("decoded N(0, I)", prior)):
        sure = (reader.probs(images).max(1).values >= 0.9).float().mean()
        print(f"{name:16}: reader sure of {sure:.3f}, mean pixel {images.mean():.3f}")
