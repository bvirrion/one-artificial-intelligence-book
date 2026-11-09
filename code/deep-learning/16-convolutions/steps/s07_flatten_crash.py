import torch
from lab.nets import mlp
from torch import nn

model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 7 * 7, 10),
)

h = torch.zeros(64, 1, 28, 28)
print(f"{'input':10s} {tuple(h.shape)}")
for layer in model:
    h = layer(h)
    count = sum(p.numel() for p in layer.parameters())
    print(f"{type(layer).__name__:10s} {str(tuple(h.shape)):18s} {count:6d} parameters")
print(f"CNN total {sum(p.numel() for p in model.parameters()):7d}")
print(f"MLP total {sum(p.numel() for p in mlp([784, 256, 10]).parameters()):7d}")
