import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.denoisers import UNet
from lab.diffusion import ddim_sample, diffusion_loss
from lab.genmetrics import fid_from_features
from lab.gentrain import EMA
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from lab.runcache import atomic_save, cache_dir, fingerprint

CH18 = Path(__file__).resolve().parents[2] / "18-project-from-points-to-small-images"
sys.path.insert(0, str(CH18 / "steps"))
from s05_planted import rescaled  # noqa: E402

SCHEDULE, HALF_LIVES = rescaled(100), (0, 25, 100, 400, 1600)  # half-lives in steps; 0 is raw
TRAIN_X, TRAIN_Y, TEST_X, TEST_Y = load_fashion()


def shrink(x, size):
    """Images in [0, 1] at 28 x 28 to [-1, 1] at size x size, by area averaging."""
    return F.interpolate(x, size=(size, size), mode="area") * 2 - 1


def network(classes=0):
    torch.manual_seed(0)
    return UNet(1, base=16, attention=(False, False), num_classes=classes)


def train(key, x, steps, size=lambda step: 16, y=None, every=500):
    """Weights at every `every` steps: the raw model and an EMA per half-life. Cached."""
    path = cache_dir() / f"gi25-{key}-{fingerprint(Path(__file__), key, steps, x.shape)}.pt"
    if path.exists():
        return torch.load(path)
    model, g = network(10 if y is not None else 0), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    emas = {h: EMA(model, 0.5 ** (1 / h)) for h in HALF_LIVES if h}
    sizes, saved = {s: shrink(x, s) for s in {size(k) for k in range(1, steps + 1)}}, {}
    for step in range(1, steps + 1):
        idx = torch.randint(len(x), (128,), generator=g)
        loss = diffusion_loss(model, SCHEDULE, sizes[size(step)][idx], g, target="v",
                              cond=None if y is None else y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for ema in emas.values():
            ema.update(model)
        if step % every == 0:
            copies = {0: model.state_dict(), **{h: e.state_dict() for h, e in emas.items()}}
            saved[step] = {h: {k: v.clone() for k, v in w.items()} for h, w in copies.items()}
    atomic_save(saved, path)
    return saved


def load(weights, classes=0):
    model = network(classes)
    model.load_state_dict(weights)
    return model.eval()


def sample(model, n=2000, seed=0, cond=None):
    """n samples at 16 x 16 by 20 DDIM steps, in [0, 1] at 28 x 28 for the classifier."""
    g = torch.Generator().manual_seed(seed)
    x = ddim_sample(model, SCHEDULE, (n, 1, 16, 16), g, steps=20, cond=cond, target="v")
    return F.interpolate((x.clamp(-1, 1) + 1) / 2, size=(28, 28), mode="bilinear")


def blown_up(x):
    """Real images through the same 16 x 16 bottleneck as the samples."""
    return F.interpolate((shrink(x, 16) + 1) / 2, size=(28, 28), mode="bilinear")


REF = blown_up(TEST_X)


def fid(images):
    net = fashion_classifier()
    return fid_from_features(net.embed(REF, 3), net.embed(images, 3))


if __name__ == "__main__":
    run = train("plain", TRAIN_X, 3000)
    floor = fid(blown_up(TRAIN_X[-2000:]))  # real images, for scale
    print(f"2,000 real images at 16 x 16: FID {floor:.1f}, the floor at this sample count")
    for h in HALF_LIVES:
        name = "raw weights" if h == 0 else f"EMA, half-life {h:4} steps"
        print(f"{name:26}: FID {fid(sample(load(run[3000][h]))):5.1f}")
