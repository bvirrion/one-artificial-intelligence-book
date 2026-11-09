import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()


def turn(images):
    """Rotate each image by 180 degrees with probability 1/2."""
    return torch.where(torch.rand(len(images), 1, 1, 1) < 0.5, images.flip(2, 3), images)


def train(augment=None, epochs=60, seed=0):
    """Adam on a 64-128-10 network over the 1,400 training digits -> the trained network."""
    torch.manual_seed(seed)
    model = mlp((64, 128, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(train_y)).split(64):
            images = augment(train_x[batch]) if augment else train_x[batch]
            loss = F.cross_entropy(model(images.flatten(1)), train_y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


sixes = test_x[test_y == 6].flip(2, 3).flatten(1)
for name, augment in (("no augmentation", None), ("half turned", turn)):
    for seed in range(3):
        model = train(augment, seed=seed)
        with torch.no_grad():
            acc = (model(test_x.flatten(1)).argmax(1) == test_y).float().mean().item()
            read_as_nine = (model(sixes).argmax(1) == 9).float().mean().item()
        print(f"{name:15s} seed {seed}  test acc {acc:.3f}   turned test sixes read as 9: {read_as_nine:.2f}")
