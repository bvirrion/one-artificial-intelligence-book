import torch
from lab.scenes import BACKGROUND
from s01_partial import SCENES
from s06_replace import KNOWN, SOME, inpaint


def pairs(x, dim):  # each pair of neighbouring pixels along dim, as (first, second)
    return x.narrow(dim, 0, 31), x.narrow(dim, 1, 31)


def seam(images):
    """The steps in value between neighbouring pixels, one known and one filled -> (in the
    images, in the real scenes, where both sides are background)."""
    steps, real = [], []
    for dim in (2, 3):
        a, b = pairs(KNOWN, dim)
        border = (a != b).expand(-1, 3, -1, -1)
        for x, out in ((images, steps), (SCENES.images[:SOME], real)):
            first, second = pairs(x, dim)
            out.append((first - second).abs()[border])
    return torch.cat(steps), torch.cat(real)


def at_edge(images):
    """The share of border pairs whose filled pixel belongs to a drawn object."""
    drawn = ((images - torch.tensor(BACKGROUND).view(1, 3, 1, 1)).norm(dim=1) > 0.25)[:, None]
    hits = []
    for dim in (2, 3):
        a, b = pairs(KNOWN, dim)
        filled = torch.where(a == 0, *pairs(drawn, dim))
        hits.append(filled[a != b])
    return float(torch.cat(hits).float().mean())


if __name__ == "__main__":
    filled = inpaint()[0]
    step, real = seam(filled)
    print(f"across the hole's border: mean step {step.mean():.3f}, in the real scenes"
          f" {real.mean():.3f}; steps above 0.1: {(step > 0.1).float().mean():.1%}")
    print(f"border pairs where a drawn object reaches the edge: {at_edge(filled):.1%}")
