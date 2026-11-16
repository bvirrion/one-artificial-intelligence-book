import torch
from lab.genmetrics import nearest_distance
from s05_train import fashion
from s11_prior import code_grids, trained_prior
from torch.nn import functional as F


def sample(prior, n, generator):
    """Draw codes one position at a time, in raster order."""
    idx = torch.zeros(n, 7, 7, dtype=torch.long)
    with torch.no_grad():
        for r in range(7):
            for c in range(7):
                p = F.softmax(prior(idx)[:, :, r, c], dim=1)
                idx[:, r, c] = torch.multinomial(p, 1, generator=generator)[:, 0]
    return idx


if __name__ == "__main__":
    model, prior = trained_prior()
    tx, vx = fashion()
    p = torch.bincount(code_grids(model, tx).flatten(), minlength=512).float() / (len(tx) * 49)
    g = torch.Generator().manual_seed(1)
    grids = {"the test images' own codes": code_grids(model, vx[:1000]),
             "codes drawn independently": torch.multinomial(p, 49000, True, generator=g).view(-1, 7, 7),
             "codes from the PixelCNN": sample(prior, 1000, g)}
    train = tx.flatten(1)
    print(f"test images: median distance to the nearest training image"
          f" {nearest_distance(vx[:1000].flatten(1), train)[0].median():.2f}")
    for name, idx in grids.items():
        with torch.no_grad():
            d = nearest_distance(model.decode(idx).flatten(1), train)[0].median()
        print(f"{name:27s} decoded: {d:.2f}")
