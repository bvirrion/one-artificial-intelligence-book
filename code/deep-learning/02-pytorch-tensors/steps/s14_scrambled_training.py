import torch
from torch import nn

SIZE = 16


def shapes(n, generator):
    """n images (NHWC, as a loader often gives them) of a square, a cross or a ring, at a random place."""
    images, labels = torch.zeros(n, SIZE, SIZE, 3), torch.randint(0, 3, (n,), generator=generator)
    corner = torch.randint(0, SIZE - 8, (n, 2), generator=generator)
    colour = 0.5 + 0.5 * torch.rand(n, 3, generator=generator)
    for i in range(n):
        r, c = corner[i].tolist()
        patch = torch.zeros(8, 8, dtype=torch.bool)
        if labels[i] == 0:
            patch[1:7, 1:7] = True
        elif labels[i] == 1:
            patch[3:5, :] = True
            patch[:, 3:5] = True
        else:
            patch[1:7, 1:7] = True
            patch[3:5, 3:5] = False
        images[i, r : r + 8, c : c + 8][patch] = colour[i]
    return images + 0.1 * torch.randn(n, SIZE, SIZE, 3, generator=generator), labels


def to_nchw_right(batch):
    return batch.permute(0, 3, 1, 2)


def to_nchw_wrong(batch):
    return batch.reshape(-1, 3, SIZE, SIZE)


def cnn():
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                         nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 3))


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * SIZE * SIZE, 128), nn.ReLU(), nn.Linear(128, 3))


def score(make, convert, seed):
    g = torch.Generator().manual_seed(seed)
    train_x, train_y = shapes(2000, g)
    test_x, test_y = shapes(1000, g)
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(300):
        idx = torch.randint(0, 2000, (64,), generator=g)
        loss = nn.functional.cross_entropy(model(convert(train_x[idx])), train_y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (model(convert(test_x)).argmax(1) == test_y).float().mean().item()


for name, make in (("cnn", cnn), ("mlp", mlp)):
    right = [score(make, to_nchw_right, s) for s in range(3)]
    wrong = [score(make, to_nchw_wrong, s) for s in range(3)]
    print(name, "permute", [round(a, 3) for a in right], " reshape", [round(a, 3) for a in wrong])
