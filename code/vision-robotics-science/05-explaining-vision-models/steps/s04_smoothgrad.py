"""SmoothGrad: the gradient averaged over 25 copies of the input with noise of standard
deviation 0.15. The same nearby-input test as s03."""
import torch
from explain import data, grad_input, gradient, rank, smoothgrad, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
torch.manual_seed(0)
methods = {"gradient": gradient, "grad x input": grad_input, "SmoothGrad": smoothgrad}
for name, method in methods.items():
    m = method(model, x, c)
    near = [rank(m, method(model, x + 0.02 * torch.randn_like(x), c)) for _ in range(5)]
    print(f"{name:>12}: rank correlation with a nearby input's map"
          f" {sum(near).mean() / 5:.3f}")
