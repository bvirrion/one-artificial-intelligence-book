"""Batch 64 at lr 0.03, then batch 256 at the same lr and at four times it: 10 epochs on 10,000 Fashion-MNIST images."""
import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
for batch_size, lr in ((64, 0.03), (256, 0.03), (256, 0.12)):
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for _ in range(10):
        for batch in torch.randperm(10000).split(batch_size):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
        full = F.cross_entropy(model(x), y).item()
    print(f"batch {batch_size:3d}  lr {lr:.2f}  steps {10 * len(torch.randperm(10000).split(batch_size)):4d}"
          f"  training loss {full:.3f}  test {accuracy:.3f}")
