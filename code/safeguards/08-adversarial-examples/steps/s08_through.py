import robust as r
import torch
import torch.nn.functional as F

train_x, train_y, test_x, test_y = r.data()
model = r.net("standard")
print(f"no defence: clean {r.accuracy(model, test_x, test_y):.3f},",
      f"PGD-10 {r.accuracy(model, r.pgd(model, test_x, test_y), test_y):.3f}")
guarded = r.Rounded(model, levels=4)  # every pixel to 0, 1/3, 2/3 or 1 before the network
print(f"rounded to 4 levels: clean {r.accuracy(guarded, test_x, test_y):.3f}")
x = test_x[:100].clone().requires_grad_(True)
(grad,) = torch.autograd.grad(F.cross_entropy(guarded(x), test_y[:100]), x)
print(f"gradient through the rounding: {(grad != 0).sum().item()} nonzero entries")
through = r.Rounded(model, levels=4, through=True)  # same forward, identity backward
for steps in (10, 40):
    adv = r.pgd(through, test_x, test_y, r.EPS, steps=steps)  # attack the copy...
    print(f"  PGD-{steps} through the rounding:",  # ...and score the real defence
          f"accuracy {r.accuracy(guarded, adv, test_y):.3f}")
