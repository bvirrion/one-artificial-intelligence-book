import torch
from lab.images import make_shapes
from lab.probe import linear_probe
from s01_views import shift
from s02_matrix import encoder
from s04_train import codes, trained
from torch.nn import functional as F

# four colours, each a reordering of the same three channel values
COLOURS = torch.tensor([[0.9, 0.5, 0.1], [0.1, 0.5, 0.9], [0.5, 0.9, 0.1], [0.9, 0.1, 0.5]])


def coloured_shapes(n, seed):
    """lab.images shapes at 16 x 16, painted one of four colours -> images, shape, colour."""
    x, shape = make_shapes(n, seed, size=16)
    colour = torch.randint(4, (n,), generator=torch.Generator().manual_seed(seed + 1_000))
    return x * COLOURS[colour][:, :, None, None], shape, colour


def shapes(n, seed):
    x, shape, _ = coloured_shapes(n, seed)
    return x, shape


def reorder(x, g):
    """Each image's three channels in a random order."""
    order = torch.stack([torch.randperm(3, generator=g) for _ in range(len(x))])
    return torch.gather(x, 1, order[:, :, None, None].expand_as(x))


def zoom(x, g, smallest=0.3):
    """A random square of 30 to 100 % of the side, scaled back up to the full image."""
    n = len(x)
    side = smallest + (1 - smallest) * torch.rand(n, generator=g)
    centre = (1 - side)[:, None] * (2 * torch.rand(n, 2, generator=g) - 1)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = side, side, centre
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def place(x, g):
    return shift(x, g, pad=3)


def place_reorder(x, g):
    return reorder(place(x, g), g)


def place_reorder_zoom(x, g):
    return reorder(zoom(place(x, g), g), g)


def two_probes(f):
    train_x, train_shape, train_colour = coloured_shapes(1_000, seed=1)
    test_x, test_shape, test_colour = coloured_shapes(2_000, seed=2)
    a, b = codes(f, train_x), codes(f, test_x)
    shape = linear_probe(a, train_shape, b, test_shape)
    return shape, linear_probe(a, train_colour, b, test_colour)


if __name__ == "__main__":
    print("augmentations        probe: shape  colour")
    rows = [("pixels", torch.nn.Flatten()), ("untrained encoder", encoder())]
    for name in ("place", "place_reorder", "place_reorder_zoom"):
        f, _, _ = trained(data="s10_sameness:shapes", n=5_000, steps=500,
                          augment=f"s10_sameness:{name}")
        rows.append((name, f))
    for name, f in rows:
        shape, colour = two_probes(f)
        print(f"{name:20s}        {shape:.3f}   {colour:.3f}")
