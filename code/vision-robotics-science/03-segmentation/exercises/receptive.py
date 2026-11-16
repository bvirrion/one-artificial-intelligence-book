"""Exercise 2: the receptive field of the FCN's encoder, by the recurrence and by a gradient."""
import _load  # noqa: F401
import torch
from segnets import FCN

r, jump = 1, 1
for k, s in [(3, 2), (3, 2), (3, 2), (3, 1)]:
    r, jump = r + (k - 1) * jump, jump * s
    print(f"conv {k} x {k} stride {s}: receptive field {r}, jump {jump}")
torch.manual_seed(0)
net = FCN()
x = torch.zeros(1, 3, 64, 64, requires_grad=True)
net.encoder(x)[0, :, 4, 4].sum().backward()
cols = (x.grad.abs().sum((0, 1, 2)) > 0).nonzero().ravel()
print(f"cell (4, 4) of the 8 x 8 grid depends on input columns {cols.min().item()}"
      f" to {cols.max().item()}: {len(cols)} pixels")
