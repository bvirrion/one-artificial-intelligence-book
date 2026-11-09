"""What `mean` means with class weights: a weighted mean, divided by the sum of the weights."""
import torch
from torch.nn import functional as F

logits = torch.tensor([[3.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
y = torch.tensor([0, 1, 1])
each = F.cross_entropy(logits, y, reduction="none")
w = torch.tensor([3.0, 1.0])
print("per example", each.tolist())
print("weight=[3,1], mean:", F.cross_entropy(logits, y, weight=w).item())
print("sum of w*each / sum of w:", ((w[y] * each).sum() / w[y].sum()).item())
print("sum of w*each / batch:", ((w[y] * each).mean()).item())
