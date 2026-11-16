import torch
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from s08_images import class_audit, models


def spread(x, clf, ref_x, ref_y, sure=0.9, keep=200):
    """Per class: mean distance between the sure samples' features, over the same for real
    images of that class; None where fewer than 10 samples are sure of the class."""
    conf, cls = clf.probs(x).max(1)
    f, ref = clf.embed(x), clf.embed(ref_x)
    out = []
    for c in range(10):
        mine, real = f[(cls == c) & (conf > sure)][:keep], ref[ref_y == c][:keep]
        out.append(None if len(mine) < 10 else (torch.pdist(mine).mean()
                                                / torch.pdist(real).mean()).item())
    return out


def templates(x, y, clf, n, g, noise=0.05):
    """The planted model: per class, the image of the first 500 the classifier is surest of,
    drawn again and again with a little pixel noise."""
    probs = clf.probs(x[:500])
    pick = torch.stack([probs[:, c].argmax() for c in range(10)])
    idx = pick[torch.randint(10, (n,), generator=g)]
    return (x[idx] + noise * torch.randn(n, 1, 28, 28, generator=g)).clamp(0, 1)


if __name__ == "__main__":
    clf, (tx, ty, vx, vy) = fashion_classifier(), load_fashion()
    found = models()
    found["templates"] = templates(tx, ty, clf, 2000, torch.Generator().manual_seed(3))
    for name, x in found.items():
        classes, share, _ = class_audit(x, clf)
        s = spread(x, clf, vx[2000:4000], vy[2000:4000])
        cells = " ".join("  -" if v is None else f"{v:.2f}" for v in s)
        print(f"{name:14s} classes {classes:2d}, sure {share:.2f}; spread {cells}")
