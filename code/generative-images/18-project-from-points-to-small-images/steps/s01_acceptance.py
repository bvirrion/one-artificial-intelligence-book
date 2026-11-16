import torch
from lab.diffusion import linear_schedule
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from lab.toy2d import mixture, modes_covered

# name: (direction, limit); +1 means "at most", -1 means "at least"
LIMITS = {"end SNR": (+1, 1e-3), "modes": (-1, 8),
          "brightness": (+1, 0.01), "classes": (+1, 0.08)}


def reference():
    """Test images in [0, 1] that no candidate below is drawn from."""
    return load_fashion()[2][1000:]


def classes(x):
    """The share of each of the 10 classes, as chapter 6's classifier reads x in [0, 1]."""
    return torch.bincount(fashion_classifier().probs(x).argmax(1), minlength=10) / len(x)


def measure(snr, points, images, ref):
    """images in [0, 1]; the gaps are to ref: mean pixel, and half the summed class gaps."""
    return {"end SNR": float(snr), "modes": modes_covered(points, mixture("ring8"))["modes"],
            "brightness": float((images.mean() - ref.mean()).abs()),
            "classes": float((classes(images) - classes(ref)).abs().sum() / 2)}


def verdict(scores):
    """One line: each measure with its pass or FAIL, and whether all four pass."""
    ok = {k: LIMITS[k][0] * (v - LIMITS[k][1]) <= 0 for k, v in scores.items()}
    cells = [f"{k} {v:.3g} {'pass' if ok[k] else 'FAIL'}" for k, v in scores.items()]
    return "  ".join(cells), all(ok.values())


if __name__ == "__main__":
    ref, g = reference(), torch.Generator().manual_seed(0)
    ring, real = mixture("ring8").sample(4000, g), load_fashion()[2][:1000]
    noise = torch.rand(1000, 1, 28, 28, generator=g)
    candidates = {"real data": (linear_schedule(1000), ring, real),
                  "broken": (linear_schedule(10), ring / 2, noise)}
    for name, (schedule, points, images) in candidates.items():
        line, passed = verdict(measure(schedule.snr()[-1], points, images, ref))
        print(f"{name}: {'ACCEPT' if passed else 'REJECT'}\n  {line}")
