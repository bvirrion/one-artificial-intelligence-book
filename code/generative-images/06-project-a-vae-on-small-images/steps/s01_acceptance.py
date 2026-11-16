import torch
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier
from lab.images import load_fashion

N = 2000
# name: (direction, limit); +1 means "at most", -1 means "at least"
LIMITS = {"rebuild": (+1, 0.020), "confident": (-1, 0.60),
          "frechet": (+1, 20.0), "copy": (-1, 0.90)}


def data():
    """Training images, and two disjoint parts of the test set: to rebuild, to compare."""
    tx, _, vx, _ = load_fashion()
    return tx, vx[:N], vx[N:2 * N]


def nearest(x, train, chunk=250):
    """Each image's distance to its nearest training image (the copy check of chapter 1)."""
    flat = train.flatten(1)
    parts = [torch.cdist(x[i:i + chunk].flatten(1), flat).min(1).values
             for i in range(0, len(x), chunk)]
    return torch.cat(parts)


def measure(rebuilds, originals, samples, reference, train):
    reader = fashion_classifier()
    confident = reader.probs(samples).max(1).values >= 0.9
    copy = nearest(samples, train).median() / nearest(reference, train).median()
    return {"rebuild": float(((rebuilds - originals) ** 2).mean()),
            "confident": float(confident.float().mean()),
            "frechet": fid_from_features(reader.embed(reference), reader.embed(samples)),
            "copy": float(copy)}


def verdict(scores):
    """One line: each measure with its pass or FAIL, and whether all four pass."""
    ok = {k: LIMITS[k][0] * (v - LIMITS[k][1]) <= 0 for k, v in scores.items()}
    cells = [f"{k} {v:6.3f} {'pass' if ok[k] else 'FAIL'}" for k, v in scores.items()]
    return "  ".join(cells), all(ok.values())


if __name__ == "__main__":
    train, test, reference = data()
    noise = torch.rand(test.shape, generator=torch.Generator().manual_seed(0))
    blank = test.mean(0, keepdim=True).expand_as(test)
    for name, rebuilds, samples in (("real images", test, test), ("noise", blank, noise)):
        line, passed = verdict(measure(rebuilds, test, samples, reference, train))
        print(f"{name}: {'ACCEPT' if passed else 'REJECT'}\n  {line}")
