"""Overfitting one batch of 2, 64 and 512 images: the loss after 25, 100 and 200 steps, healthy and detached."""
import torch
from lab.debug import overfit_one_batch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()


class Net(nn.Module):
    def __init__(self, detach):
        super().__init__()
        self.inp, self.mid, self.out, self.detach = nn.Linear(784, 256), nn.Linear(256, 256), nn.Linear(256, 10), detach

    def forward(self, images):
        h = torch.relu(self.inp(images.flatten(1)))
        h = h.detach() if self.detach else h
        return self.out(torch.relu(self.mid(h)))


for detach in (False, True):
    for size in (2, 64, 512):
        torch.manual_seed(0)
        trace = overfit_one_batch(Net(detach), train_x[:size], train_y[:size], F.cross_entropy)
        print(f"{'detached' if detach else 'healthy':8s} batch {size:3d}: loss after 25, 100, 200 steps "
              f"{trace[24]:.4f} {trace[99]:.4f} {trace[199]:.4f}")
