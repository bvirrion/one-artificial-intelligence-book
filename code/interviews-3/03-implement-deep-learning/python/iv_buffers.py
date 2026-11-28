import torch
from torch import nn


class RunningCentre(nn.Module):
    """Subtracts a running mean of its inputs, then scales by a learned weight."""

    def __init__(self, d, momentum=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))  # trained by the optimiser
        self.register_buffer("running_mean", torch.zeros(d))  # state, not trained
        self.momentum = momentum

    def forward(self, x):
        if self.training:
            with torch.no_grad():  # the update itself must not enter the graph
                m = self.momentum
                self.running_mean.mul_(1 - m).add_(m * x.mean(0))
        return (x - self.running_mean) * self.weight
