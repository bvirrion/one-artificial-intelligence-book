"""How noisy is a gradient map? Maps of 100 test images against maps of the same images
with noise of standard deviation 0.02 added, which no one could see: mean rank
correlation."""
import torch
from explain import data, grad_input, gradient, rank, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
torch.manual_seed(0)
for name, method in {"gradient": gradient, "grad x input": grad_input}.items():
    m = method(model, x, c)
    near = [rank(m, method(model, x + 0.02 * torch.randn_like(x), c)) for _ in range(5)]
    print(f"{name:>12}: rank correlation with a nearby input's map"
          f" {sum(near).mean() / 5:.3f}")
