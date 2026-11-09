import math

import torch
from lab.images import load_digits
from lab.nets import mlp
from torch import nn

train_x, train_y, _, _ = load_digits()
torch.manual_seed(0)
model = mlp((64, 128, 10))
loss = nn.functional.cross_entropy(model(train_x.flatten(1)), train_y)
print(f"untrained loss {loss.item():.4f}, ln 10 = {math.log(10):.4f}")
assert abs(loss.item() - math.log(10)) < 0.2, "the first loss is not what an untrained model should give"
