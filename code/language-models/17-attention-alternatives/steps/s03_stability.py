import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from mixers import SSM  # noqa: E402

for a in (0.9, 1.0, 1.1):
    print(f"a = {a}: a**64 = {a**64:.3g}, a**512 = {a**512:.3g}, a**1024 in float32 = "
          f"{torch.tensor(a) ** 1024:.3g}")


class Unstable(SSM):
    def decays(self):
        return torch.full_like(self.log_rate, 1.1)  # an eigenvalue above 1


torch.manual_seed(0)
x, target = torch.randn(1, 1024, 64), torch.randint(64, (1, 1024))
for layer in (SSM(64), Unstable(64)):
    y = layer(x)
    loss = F.cross_entropy(y[0], target[0])
    bad = (~y.isfinite()).sum().item()
    print(f"{type(layer).__name__:8s} non-finite outputs {bad:6d}  loss {loss.item():.3f}")
layer = SSM(64)
with torch.no_grad():
    for value in (-10.0, 0.0, 10.0):
        layer.log_rate.fill_(value)
        print(f"log_rate {value:+5.1f}: decay {layer.decays().max().item():.7f}")
