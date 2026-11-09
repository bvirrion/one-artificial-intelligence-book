import torch
from torch.nn import functional as F

y = torch.tensor([1.0])
print("      z   BCE on sigmoid   its gradient   with logits   its gradient")
for value in (-1.0, -20.0, -50.0, -200.0):
    a = torch.tensor([value], requires_grad=True)
    loss_a = F.binary_cross_entropy(torch.sigmoid(a), y)
    loss_a.backward()
    b = torch.tensor([value], requires_grad=True)
    loss_b = F.binary_cross_entropy_with_logits(b, y)
    loss_b.backward()
    print(f"{value:7.0f}  {loss_a.item():15.4f}  {a.grad.item():13.4f}  {loss_b.item():12.4f}  {b.grad.item():13.4f}")
