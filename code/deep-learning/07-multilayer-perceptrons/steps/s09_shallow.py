import torch
from lab.nets import mlp
from torch import nn


def target(x, k):
    for _ in range(k):
        x = 2 * torch.relu(x) - 4 * torch.relu(x - 0.5) + 2 * torch.relu(x - 1)
    return x


x = torch.linspace(0, 1, 1024).unsqueeze(1)
print("the constant 0.5 scores 0.0833 on every one of these targets")
for k in (2, 3, 4, 6):
    y = target(x, k)
    width = (10 * k - 1) // 3
    errors = []
    for seed in range(3):
        torch.manual_seed(seed)
        model = mlp((1, width, 1))
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(5000):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        errors.append(round(loss.item(), 4))
    n = sum(p.numel() for p in model.parameters())
    print(f"{2**k:3d} pieces: one hidden layer, width {width:2d}, {n:2d} parameters, "
          f"at most {width + 1:2d} pieces: {errors}")
