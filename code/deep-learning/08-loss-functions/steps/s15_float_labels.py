import torch
from torch.nn import functional as F

logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
print(F.cross_entropy(logits, torch.tensor([0, 1])).item())
print(F.cross_entropy(logits, torch.tensor([0.0, 1.0])).item())
