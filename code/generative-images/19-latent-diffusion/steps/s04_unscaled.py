import sys
from pathlib import Path

import torch
from lab.denoisers import UNet
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from s02_first_stage import BETA, decode, latents
from s02_shapes import run  # chapter 18
from s05_planted import rescaled  # chapter 18

SHAPE, T = (4, 7, 7), 100
RAW = {"latent-raw": BETA, "latent-raw-beta0": 0.0}  # unscaled latents of two first stages


def network():
    return UNet(4, base=32, attention=(False, True))


def latent_model(name, here, beta=BETA, scale=1.0, steps=6000):
    """Chapter 18's loop, schedule and target, on the first stage's latents times scale."""
    return run(name, Path(here), network, lambda: latents(beta) * scale, SHAPE, rescaled(T),
               steps=steps)


def judge(images, ref=None):
    """Frechet distance on the reader's features, half the summed class gaps, and the
    share of images the reader is sure of, all against 2,000 held-out test images."""
    reader, ref = fashion_classifier(), load_fashion()[2][2000:4000] if ref is None else ref
    p, q = reader.probs(images), reader.probs(ref)
    share = [torch.bincount(r.argmax(1), minlength=10) / len(r) for r in (p, q)]
    return {"Frechet": fid_from_features(reader.embed(ref), reader.embed(images)),
            "class gap": float((share[0] - share[1]).abs().sum() / 2),
            "sure": float((p.max(1).values >= 0.9).float().mean())}


def line(name, scores):
    return f"{name:24}: " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    latent_model(sys.argv[2], __file__, RAW[sys.argv[2]])
elif __name__ == "__main__":
    print(line("test images", judge(load_fashion()[2][:1000])))
    for name, beta in RAW.items():
        z = latent_model(name, __file__, beta)[1]["samples"]
        print(f"beta {beta}: samples' std {z.std():.3f}, data's {latents(beta).std():.3f}")
        print(line("  unscaled latent model", judge(decode(fashion_vae(beta), z))))
