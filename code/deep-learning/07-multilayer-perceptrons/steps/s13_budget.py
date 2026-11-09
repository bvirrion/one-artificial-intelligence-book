import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch import nn

train_x, train_y, test_x, test_y = load_fashion()
SHAPES = {"1 hidden, width 256": (784, 256, 10), "2 hidden, width 205": (784, 205, 205, 10),
          "4 hidden, width 161": (784, 161, 161, 161, 161, 10), "8 hidden, width 122": (784, *[122] * 8, 10)}
for name, sizes in SHAPES.items():
    scores = []
    for seed in range(3):
        torch.manual_seed(seed)
        model = mlp(sizes)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(5):
            order = torch.randperm(60000)
            for i in range(0, 60000, 64):
                batch = order[i : i + 64]
                loss = nn.functional.cross_entropy(model(train_x[batch].flatten(1)), train_y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores.append((model(test_x.flatten(1)).argmax(1) == test_y).float().mean().item())
    n = sum(p.numel() for p in model.parameters())
    print(f"{name}  {n:6d} parameters  test {min(scores):.3f} to {max(scores):.3f}")
