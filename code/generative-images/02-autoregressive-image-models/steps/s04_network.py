import torch
from s01_sequence import LEVELS, digits
from s03_mask import MaskedConv2d
from torch import nn


class PixelCNN(nn.Module):
    """A first masked layer, then residual masked-B layers, then 17 logits per pixel."""

    def __init__(self, width=32, layers=5, first="A", seed=0):
        torch.manual_seed(seed)
        super().__init__()
        self.first = MaskedConv2d(1, width, 3, first)
        self.body = nn.ModuleList(MaskedConv2d(width, width, 3, "B") for _ in range(layers))
        self.head = nn.Sequential(nn.ReLU(), MaskedConv2d(width, LEVELS, 1, "B"))

    def forward(self, x):
        h = self.first(x.float() / (LEVELS - 1))
        for conv in self.body:
            h = h + conv(torch.relu(h))
        return self.head(h)  # (B, LEVELS, H, W)


if __name__ == "__main__":
    train, *_ = digits()
    model = PixelCNN()
    logits = model(train[:5])
    print("input", tuple(train[:5].shape), "-> logits", tuple(logits.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
