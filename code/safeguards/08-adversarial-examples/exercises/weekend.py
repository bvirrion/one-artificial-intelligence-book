"""Weekend problem: the linear explanation. For a score s(x) with gradient g, a step of -eps sign(g) changes s by
-eps ||g||_1 to first order: a bound that grows with the number of inputs. Checked on the standard network's margin
(true logit minus the best other) over the first 200 test images it gets right."""
import common  # noqa: F401
import robust as r
import torch

_, _, x, y = r.data()
model = r.net("standard")
with torch.no_grad():
    keep = model(x).argmax(1) == y
x, y = x[keep][:200], y[keep][:200]


def margins(inputs):
    logits = model(inputs)
    true = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.scatter(1, y[:, None], float("-inf")).max(1).values
    return true - other


x0 = x.clone().requires_grad_(True)
m0 = margins(x0)
(g,) = torch.autograd.grad(m0.sum(), x0)
l1 = g.flatten(1).abs().sum(1)
print(f"margin: median {m0.median():.2f}; ||g||_1: median {l1.median():.1f} over 784 pixels")
for grey in (1, 2, 4, 8):
    eps = grey / 255
    with torch.no_grad():
        moved = margins(x - eps * g.sign())  # the linear model's worst step, no clip
    predicted = (m0 - eps * l1).detach()
    ratio = ((m0 - moved) / (eps * l1)).median().item()
    print(f"eps {grey}/255: predicted flips {(predicted < 0).sum().item():>3}, actual "
          f"{(moved < 0).sum().item():>3} of 200; actual drop / eps||g||_1, median {ratio:.2f}")

digits = r.net("standard", name="digits")  # the same network on 8 x 8 inputs
dx, dy = r.data("digits")[2:]
dx = dx.clone().requires_grad_(True)
logits = digits(dx)
(dg,) = torch.autograd.grad(logits.gather(1, dy[:, None]).sum(), dx)
fx = x[:200].clone().requires_grad_(True)
(fg,) = torch.autograd.grad(model(fx).gather(1, y[:200, None]).sum(), fx)
for name, grad, n in (("digits", dg, 64), ("fashion", fg, 784)):
    a = grad.flatten(1).abs()
    print(f"{name:<8}n = {n:>3}: mean |g_i| {a.mean():.4f}, mean ||g||_1 {a.sum(1).mean():.2f}")
