"""Backprop to chart dependencies: the gradient of example 0's loss with respect to every input of the batch.

In a healthy network only example 0's own input gets a gradient. A reshape that mixes the batch shows at once.
"""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
images, labels = train_x[:8].clone().requires_grad_(True), train_y[:8]
torch.manual_seed(0)
layers = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
for name, flatten in (("flatten(1)", lambda t: t.flatten(1)), ("view(784, -1).t()", lambda t: t.view(784, -1).t())):
    images.grad = None
    out = layers(flatten(images))
    F.cross_entropy(out[:1], labels[:1]).backward()
    reached = (images.grad.flatten(1).abs().sum(1) > 0).tolist()
    print(f"{name:18s} output shape {tuple(out.shape)}   inputs reached by example 0's loss: "
          f"{[i for i, r in enumerate(reached) if r]}")
