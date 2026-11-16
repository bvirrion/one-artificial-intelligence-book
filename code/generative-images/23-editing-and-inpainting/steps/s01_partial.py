import inspect
import sys
from pathlib import Path

import torch
from lab.diffusion import ddim_sample, guided, q_sample
from lab.runcache import ROOT, atomic_save, cache_dir, fingerprint
from lab.scenes import grade, make_scenes

CH21 = Path(__file__).resolve().parents[2] / "21-text-conditioning-and-guidance"
sys.path.append(str(CH21 / "steps"))  # chapter 21's model, and through it chapter 18's
from s02_text_model import captions_to_context  # noqa: E402
from s04_train import SCHEDULE, trained  # noqa: E402

SCENES = make_scenes(64, seed=30, objects=(1,))  # the real scenes to edit
FILES = [ROOT / "code/lab" / f for f in ("diffusion.py", "denoisers.py", "scenes.py")]


def stored(key, make):
    """make() once, its tensor cached under the key, make's own source and the lab's files."""
    path = cache_dir() / f"gi23-{fingerprint(*FILES, inspect.getsource(make), key)}.pt"
    if not path.exists():
        atomic_save(make(), path)
    return torch.load(path, weights_only=True)


def regenerate(images, captions, k, scale=3.0, seed=0):
    """Noise images (in [0, 1]) to step k of the 100, then run DDIM back to 0 under the
    captions, one step per noise level: SDEdit with a deterministic sampler."""
    def make():
        g = torch.Generator().manual_seed(seed)
        x0, kk = images * 2 - 1, torch.full((len(images),), k)
        x_k = q_sample(SCHEDULE, x0, kk, torch.randn(x0.shape, generator=g))
        x = ddim_sample(guided(trained(), scale), SCHEDULE, x0.shape, g, steps=k, k_start=k,
                        cond=captions_to_context(captions), target="v", x_T=x_k)
        return ((x + 1) / 2).clamp(0, 1)
    return stored(("regenerate", images.sum().item(), captions, k, scale, seed), make)


if __name__ == "__main__":
    for k in (10, 30, 50, 70, 100):
        out = regenerate(SCENES.images, SCENES.captions, k)
        changed = ((out - SCENES.images).abs().amax(1) > 0.1).float().mean()
        passed = grade(out, SCENES.captions)["all"]
        print(f"noised to step {k:3}: pixels changed {changed:6.1%}, pass rate {passed:.3f}")
