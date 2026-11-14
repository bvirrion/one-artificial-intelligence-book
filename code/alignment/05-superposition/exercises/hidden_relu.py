"""Exercise 8: the paper's ReLU hidden layer, h = ReLU(W x), n = 10, m = 5, importance
0.75^i: how many neurons carry one feature, and how many several, as sparsity grows?"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from toy import Toy, train  # noqa: E402


class HiddenReLU(Toy):
    def forward(self, x):
        h = torch.relu(torch.einsum("imn,ibn->ibm", self.W, x))  # neurons: a privileged basis
        return torch.relu(torch.einsum("imn,ibm->ibn", self.W, h) + self.b[:, None])


starts = 64
print("sparsity  features stored  neurons: unused  one feature  several")
for s in (0.0, 0.7, 0.9, 0.99):
    model = HiddenReLU(instances=starts, n=10, m=5, seed=3)
    loss = train(model, s, 0.75 ** torch.arange(10.0), steps=4000)
    W = model.W.detach()[loss.argmin()]  # (5 neurons, 10 features), the best start
    big = W.abs() > 0.3 * W.abs().max()  # the weights that count
    per_neuron = big.sum(1)
    stored = (W.norm(dim=0) > 0.5).sum().item()
    print(f"{s:8.2f}  {stored:15d}  {(per_neuron == 0).sum().item():14d}  "
          f"{(per_neuron == 1).sum().item():11d}  {(per_neuron > 1).sum().item():7d}")
