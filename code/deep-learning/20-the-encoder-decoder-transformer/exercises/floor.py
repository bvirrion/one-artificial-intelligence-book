"""Exercise 2: the lowest loss label smoothing allows, against the loss the training printed."""
import math

import torch
from torch.nn import functional as F

K, eps = 36, 0.1  # the target vocabulary, specials included, and the smoothing of the steps
top, rest = 1 - eps + eps / K, eps / K
floor = -top * math.log(top) - (K - 1) * rest * math.log(rest)
print(f"the floor: {floor:.4f}")
logits = torch.zeros(1, K)
logits[0, 0] = math.log(top / rest)  # the best logits: the label ahead of every other word by this
print(f"cross-entropy of the best logits: {F.cross_entropy(logits, torch.tensor([0]), label_smoothing=eps):.4f}")
print(f"their probability for the label: {torch.softmax(logits, 1)[0, 0]:.4f}; gap {math.log(top / rest):.3f}")
