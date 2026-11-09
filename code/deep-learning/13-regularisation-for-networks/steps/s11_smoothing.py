import math

import torch
from torch.nn import functional as F

eps, classes, label = 0.1, 10, torch.tensor([3])
target = torch.full((classes,), eps / classes)
target[3] += 1 - eps
print(f"smoothed target: {target[3]:.2f} on the label, {target[0]:.2f} on each other class")
print(f"lowest reachable loss, the entropy of the target: {-(target * target.log()).sum():.4f}")
print(f"at the logit gap log(0.91 / 0.01) = {math.log(0.91 / 0.01):.3f}")
for gap in (0.0, 2.0, 4.0, math.log(0.91 / 0.01), 6.0, 10.0, 20.0):
    logits = torch.zeros(1, classes)
    logits[0, 3] = gap
    hard = F.cross_entropy(logits, label).item()
    smooth = F.cross_entropy(logits, label, label_smoothing=eps).item()
    by_hand = -(target * logits.log_softmax(1)).sum().item()
    print(f"gap {gap:6.3f}   hard target {hard:.4f}   smoothed {smooth:.4f}   by hand {by_hand:.4f}")
