import torch
from lab.modern import RMSNorm
from torch import nn

torch.manual_seed(0)
x = torch.randn(3, 8) + torch.tensor([[0.0], [2.0], [-5.0]])  # three vectors; two are far from mean zero
layer, rms = nn.LayerNorm(8), RMSNorm(8)
for name, y in (("LayerNorm", layer(x)), ("RMSNorm", rms(x))):
    print(f"{name:9s} mean {y.mean(dim=-1).detach().numpy().round(3)}  "
          f"root mean square {y.pow(2).mean(dim=-1).sqrt().detach().numpy().round(3)}")
centred = x - x.mean(dim=-1, keepdim=True)
print(f"on centred vectors, largest difference {(layer(centred) - rms(centred)).abs().max().item():.1e}")
by_hand = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
print(f"RMSNorm against the formula: {(rms(x) - by_hand).abs().max().item():.1e}")
print(f"parameters: LayerNorm {sum(p.numel() for p in layer.parameters())}, "
      f"RMSNorm {sum(p.numel() for p in rms.parameters())}")
