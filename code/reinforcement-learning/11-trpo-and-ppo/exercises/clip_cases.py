"""Exercise 1: one term of the clipped objective and its slope in the ratio, for four cases, clip 0.2."""
import torch

for ratio_value, adv in ((1.35, 2.0), (1.35, -2.0), (0.6, 2.0), (0.6, -2.0)):
    ratio = torch.tensor(ratio_value, requires_grad=True)
    term = torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
    term.backward()
    print(f"ratio {ratio_value}, A {adv:+.0f}: objective {term.item():+.2f}, slope {ratio.grad.item():+.1f}")
