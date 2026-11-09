"""The chapter's network with its hidden block in a ModuleList and in a plain list: what each one registers."""
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self, registered):
        super().__init__()
        self.inp = nn.Linear(784, 256)
        layers = [nn.Linear(256, 256)]
        self.blocks = nn.ModuleList(layers) if registered else layers
        self.out = nn.Linear(256, 10)

    def forward(self, images):
        h = torch.relu(self.inp(images.flatten(1)))
        for block in self.blocks:
            h = torch.relu(block(h))
        return self.out(h)


for registered in (True, False):
    model = Net(registered)
    count = sum(p.numel() for p in model.parameters())
    print(f"registered {registered!s:5s}: {count:7d} parameters, state_dict keys {list(model.state_dict())}")
    model = model.double()
    try:
        model(torch.zeros(2, 1, 28, 28, dtype=torch.float64))
        print("  after .double(): runs")
    except RuntimeError as error:
        print(f"  after .double(): RuntimeError: {str(error).splitlines()[0]}")
