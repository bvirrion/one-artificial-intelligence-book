"""A deletion curve: black out the pixels a map ranks highest, a growing share at a time,
and watch the probability of the predicted class; against pixels in a random order. 200
images."""
import torch
from explain import METHODS, data, trained

model = trained()
_, _, vx, _ = data()
x = vx[:200]
c = model(x).argmax(1)
shares = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)


def curve(order):                                       # order: (n, 784) pixel indices
    out = []
    for share in shares:
        z = x.clone().view(len(x), -1)
        z.scatter_(1, order[:, :int(share * 784)], 0.0)
        with torch.no_grad():
            p = model(z.view_as(x)).softmax(1).gather(1, c[:, None])
        out.append(f"{p.mean():.3f}")
    return " ".join(out)


torch.manual_seed(0)
print(f"{'share deleted':>13}: {' '.join(f'{s:5.0%}' for s in shares)}")
print(f"{'random':>13}: {curve(torch.rand(len(x), 784).argsort(1))}")
for name, method in METHODS.items():
    m = method(model, x, c).abs().view(len(x), -1)
    print(f"{name:>13}: {curve(m.argsort(1, descending=True))}")
