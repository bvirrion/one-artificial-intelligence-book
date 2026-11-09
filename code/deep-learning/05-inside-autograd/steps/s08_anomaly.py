import time

import torch
from torch import nn

x = torch.tensor([0.0, 4.0], requires_grad=True)
y = (0.0 * x.sqrt()).sum()
y.backward()
print("loss", y.item(), " grad", x.grad.tolist())

x = torch.tensor([0.0, 4.0], requires_grad=True)
with torch.autograd.set_detect_anomaly(True):
    y = (0.0 * x.sqrt()).sum()
    try:
        y.backward()
    except RuntimeError as e:
        print("anomaly mode:", e)

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
data = torch.randn(64, 64)


def steps(n):
    start = time.perf_counter()
    for _ in range(n):
        model(data).sum().backward()
    return (time.perf_counter() - start) / n


steps(50)
off = steps(300)
with torch.autograd.set_detect_anomaly(True):
    on = steps(300)
print(f"off {off * 1e6:.0f} us, on {on * 1e6:.0f} us, ratio {on / off:.1f}")
