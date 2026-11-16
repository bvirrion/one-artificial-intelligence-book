"""Exercise 6: the deletion curve's reference, fairer. Random order among all pixels against
random order among the pixels that are not already black, against the gradient map's order."""
import _load  # noqa: F401
import torch
from explain import data, gradient, trained

model = trained()
_, _, vx, _ = data()
x = vx[:200]
c = model(x).argmax(1)
torch.manual_seed(0)
flat = x.view(len(x), -1)
orders = {"random": torch.rand(len(x), 784).argsort(1),
          "random, object only": (torch.rand(len(x), 784) + (flat > 0)).argsort(1, descending=True),
          "gradient": gradient(model, x, c).abs().view(len(x), -1).argsort(1, descending=True)}
for name, order in orders.items():
    row = []
    for share in (0.05, 0.1, 0.2):
        z = flat.clone().scatter(1, order[:, :int(share * 784)], 0.0).view_as(x)
        with torch.no_grad():
            row.append(f"{model(z).softmax(1).gather(1, c[:, None]).mean():.3f}")
    print(f"{name:>20}: probability after deleting 5, 10, 20 %: {' '.join(row)}")
