"""Exercise 1: a linear score on a 3 x 3 image, S(x) = sum w * x. Its gradient, gradient
times input, and integrated gradients from black."""
import _load  # noqa: F401
import torch
from explain import grad_input, gradient, integrated

w = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0], [2.0, 0.0, 1.0]])
x = torch.tensor([[0.5, 0.5, 0.0], [1.0, 0.2, 0.8], [0.0, 1.0, 0.4]])
lin = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(9, 1, bias=False))
lin[1].weight.data = w.view(1, 9)
xb, c = x.view(1, 1, 3, 3), torch.tensor([0])
for name, m in [("gradient", gradient(lin, xb, c)), ("gradient x input", grad_input(lin, xb, c)),
                ("integrated, black, 10 steps", integrated(lin, xb, c, steps=10))]:
    print(f"{name:>27}: {m.view(3, 3).double().numpy().round(2).tolist()}")
print(f"score {float((w * x).sum()):.2f}; sum of integrated gradients"
      f" {float(integrated(lin, xb, c, steps=10).sum()):.2f}")
