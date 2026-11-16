"""Exercise 5: a temporal convolution over frames, initialised as the identity, against attention."""
import torch
from lab.videogen import TemporalBlock
from torch import nn


class TemporalConv(nn.Module):
    """A 1D convolution across frames at each position, kernel 3, starting as the identity."""

    def __init__(self, d, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel // 2)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.weight[:, :, kernel // 2] = torch.eye(d)

    def forward(self, h, frames):
        BF, N, d = h.shape
        x = h.view(BF // frames, frames, N, d).permute(0, 2, 3, 1).reshape(-1, d, frames)
        x = self.conv(x)
        return x.view(BF // frames, N, d, frames).permute(0, 3, 1, 2).reshape(BF, N, d)


torch.manual_seed(0)
h = torch.randn(16, 5, 32)
conv, attn = TemporalConv(32), TemporalBlock(32, 4)
print("identity at init: conv", torch.allclose(conv(h, 8), h, atol=1e-6),
      "attention", torch.equal(attn(h, 8), h))
for name, m in (("conv", conv), ("attention", attn)):
    print(f"{name:9} parameters {sum(p.numel() for p in m.parameters()):,}")
with torch.no_grad():  # trained-looking weights: how far does one block reach?
    conv.conv.weight.normal_(0, 0.05)
    attn.attn.out.weight.normal_(0, 0.05)
F = 8
h = torch.randn(F, 5, 32)
h2 = h.clone()
h2[0] += torch.randn(5, 32)  # change frame 0 only
for name, m in (("conv", conv), ("attention", attn)):
    with torch.no_grad():
        change = (m(h2, F) - m(h, F)).abs().amax(dim=(1, 2))
    print(f"{name:9} change per frame: " + " ".join(f"{v:.2f}" for v in change.tolist()))
