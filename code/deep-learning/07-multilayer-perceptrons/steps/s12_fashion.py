import time

import torch
from lab.images import FASHION_CLASSES, load_fashion
from lab.nets import mlp
from torch import nn

train_x, train_y, test_x, test_y = load_fashion()
print("train", train_x.shape, "test", test_x.shape, "values", train_x.min().item(), "to", train_x.max().item())
print("classes:", ", ".join(FASHION_CLASSES))


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x.flatten(1)).argmax(1) == y).float().mean().item()


torch.manual_seed(0)
model = mlp((784, 256, 256, 10))
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
start = time.perf_counter()
for epoch in range(5):
    order = torch.randperm(60000)
    for i in range(0, 60000, 64):
        batch = order[i : i + 64]
        loss = nn.functional.cross_entropy(model(train_x[batch].flatten(1)), train_y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch + 1}  train accuracy {accuracy(model, train_x, train_y):.3f}"
          f"  test accuracy {accuracy(model, test_x, test_y):.3f}")
print(f"{time.perf_counter() - start:.0f} s on this laptop, one core")
