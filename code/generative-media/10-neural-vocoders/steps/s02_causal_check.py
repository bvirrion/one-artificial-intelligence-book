"""The causality test: change the input at one time and see which outputs move."""
import torch
from torch import nn

torch.manual_seed(0)


class Stack(nn.Module):
    def __init__(self, causal: bool):
        super().__init__()
        self.causal = causal
        self.convs = nn.ModuleList(nn.Conv1d(8, 8, 2, dilation=2 ** i) for i in range(10))

    def forward(self, x):
        for conv in self.convs:
            d = conv.dilation[0]
            pad = (d, 0) if self.causal else (d // 2, d - d // 2)  # all on the left, or split
            x = x + torch.tanh(conv(nn.functional.pad(x, pad)))
        return x


x = torch.randn(1, 8, 3000)
for causal in (True, False):
    net = Stack(causal)
    y = net(x)
    bumped = x.clone()
    bumped[:, :, 2000] += 1.0  # change one input sample
    moved = (net(bumped) - y).abs().amax(dim=1)[0] > 1e-6
    first, last = moved.nonzero()[[0, -1], 0].tolist()
    kind = "causal" if causal else "centred"
    print(f"{kind}: changing sample 2000 moves outputs {first} to {last}")
