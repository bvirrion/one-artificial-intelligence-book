import torch
from lab.diffusion import ddim_sample
from s01_ema import SCHEDULE, TRAIN_X, load, shrink, train

BASE, PLANTED, UNSEEN = TRAIN_X[:5000], TRAIN_X[50_000:50_100], TRAIN_X[51_000:51_100]
COUNTS = torch.tensor([1, 4, 16, 64]).repeat_interleave(25)  # copies of each planted image


def with_copies():
    return torch.cat([BASE, PLANTED.repeat_interleave(COUNTS, dim=0)])


def nearest(images, samples):
    """Distance from each image, at 16 x 16, to the closest of the samples."""
    return torch.cdist(shrink(images, 16).flatten(1), samples.flatten(1)).amin(1)


def returned(run, n=4000):
    """Which planted images come back: closer to a sample than any unseen image is."""
    g = torch.Generator().manual_seed(0)
    x = ddim_sample(load(run[3000][100]), SCHEDULE, (n, 1, 16, 16), g, steps=20,
                    target="v").clamp(-1, 1)
    planted, unseen = nearest(PLANTED, x), nearest(UNSEEN, x)
    return planted, unseen, planted < unseen.min(), x


if __name__ == "__main__":
    data = with_copies()
    print(f"training set: {len(BASE):,} images and {len(data) - len(BASE):,} copies of"
          f" {len(PLANTED)} planted ones")
    planted, unseen, back, x = returned(train("copies", data, 3000))
    print(f"unseen images: nearest sample at median {unseen.median():.2f},"
          f" closest {unseen.min():.2f}")
    for c in (1, 4, 16, 64):
        mine = COUNTS == c
        print(f"{c:2} copies: nearest sample at median {planted[mine].median():.2f};"
              f" returned {int(back[mine].sum()):2} of 25")
    control = torch.cat([x, shrink(PLANTED[:1], 16)])  # a positive control: one exact copy
    print(f"control, one planted image added to the samples: returned"
          f" {bool(nearest(PLANTED[:1], control) < unseen.min())}")
