"""Exercise 6 and the weekend problem: delete k blocks of the trained 20-layer nets, ten random sets each."""
import random
import statistics

import torch
from res_steps import load
from torch import nn

names = load("s07_residual")
Block, net, train, test_x, test_y = names["Block"], names["net"], names["train"], names["test_x"], names["test_y"]


def accuracy(model):
    """Test accuracy in evaluation mode, in chunks of 2,000."""
    with torch.no_grad():
        right = sum((model(a).argmax(1) == b).sum().item()
                    for a, b in zip(test_x.split(2000), test_y.split(2000), strict=True))
    return right / len(test_y)


for plain in (True, False):
    torch.manual_seed(0)
    model = net(3, plain=plain)
    train(model)
    model.eval()
    kept = [i for i, b in enumerate(model)
            if isinstance(b, Block) and b.conv1.stride == (1, 1) and b.conv1.in_channels == b.conv1.out_channels]
    rng = random.Random(0)
    row = []
    for k in range(len(kept) + 1):
        accuracies = []
        for _ in range(10 if 0 < k < len(kept) else 1):
            drop = set(rng.sample(kept, k))
            accuracies.append(accuracy(nn.Sequential(*(m for i, m in enumerate(model) if i not in drop))))
        row.append(statistics.mean(accuracies))
    print(f"{'plain' if plain else 'residual':8s} {len(kept)} droppable blocks;"
          f" mean accuracy with k dropped, k = 0 to {len(kept)}: {' '.join(f'{a:.3f}' for a in row)}")
