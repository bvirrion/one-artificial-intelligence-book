import torch
from torch import nn

net = nn.Sequential(nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1))
with torch.no_grad():
    net[0].weight.copy_(torch.tensor([[1.0], [1.0], [1.0]]))
    net[0].bias.copy_(torch.tensor([0.0, -0.5, -1.0]))
    net[2].weight.copy_(torch.tensor([[2.0, -4.0, 2.0]]))
    net[2].bias.zero_()
    x = torch.tensor([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]).unsqueeze(1)
    for a, b in zip(x.flatten().tolist(), net(x).flatten().tolist(), strict=True):
        print(f"x = {a:5.2f}   output {b:.2f}")
