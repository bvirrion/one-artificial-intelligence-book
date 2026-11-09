import time

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:10_000].flatten(1), train_y[:10_000]
test_x = test_x.flatten(1)
EPOCHS = 3


def torch_run(seed):
    """784-256-10 in PyTorch with its defaults: float32, its own init, its own shuffling."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    opt, losses = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for _ in range(EPOCHS):
        total = []
        for batch in torch.randperm(len(y)).tensor_split(len(y) // 64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total.append(loss.item())
        losses.append(sum(total) / len(total))
    with torch.no_grad():
        accuracy = (model(test_x).argmax(1) == test_y).float().mean().item()
    return losses, accuracy


start = time.perf_counter()
losses, accuracy = torch_run(seed=0)
print(f"torch  loss by epoch {' '.join(f'{v:.4f}' for v in losses)}   test {accuracy:.4f}")
print(f"torch  {time.perf_counter() - start:.1f} s for {EPOCHS} epochs")
