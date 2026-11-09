import torch
from torch.nn import functional as F

logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
print("indices:", F.cross_entropy(logits, torch.tensor([0, 1])).item())
one_hot = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
print("one-hot floats, read as probabilities:", F.cross_entropy(logits, one_hot).item())
print("floats that are not probabilities, no error:", F.cross_entropy(logits, 5 * one_hot).item())
print("negative floats, no error:", F.cross_entropy(logits, -one_hot).item())
