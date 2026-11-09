import torch
from torch.nn import functional as F

print("    z    p correct   cross-entropy   squared error")
for z in (-8.0, -4.0, -2.0, 0.0, 2.0, 4.0):
    logits = torch.tensor([[z, 0.0]])
    p = F.softmax(logits, dim=1)
    target = torch.tensor([[1.0, 0.0]])
    ce = F.cross_entropy(logits, torch.tensor([0]))
    se = F.mse_loss(p, target)
    print(f"{z:5.0f}  {p[0, 0].item():10.5f}  {ce.item():14.4f}  {se.item():14.4f}")
