"""Exercise 7: the other randomisation of Adebayo et al., one layer at a time with the others
kept: rank correlation of each method's maps with the trained model's, 100 test images."""
import copy

import _load  # noqa: F401
import torch
from explain import METHODS, data, rank, summary, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
print(f"{'layer re-initialised':>13}: conv 1  conv 2  linear")
for name, method in METHODS.items():
    m = method(model, x, c)
    row = []
    for index in (0, 3, 7):
        alone = copy.deepcopy(model)
        torch.manual_seed(0)
        alone[index].reset_parameters()
        row.append(summary(rank(method(alone, x, c), m)))
    print(f"{name:>13}: {'  '.join(row)}")
