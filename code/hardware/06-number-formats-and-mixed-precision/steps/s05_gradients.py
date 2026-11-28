"""SMALL's gradients after 50 float32 steps, and what float16 would keep of them: the share of
nonzero entries that would round to zero, and that would be subnormal, when the loss is divided
by k as for one micro-batch of a step accumulated over k."""
import torch
import torch.nn.functional as F
from precision_runs import warm

model, _, (x, y) = warm(50)
outputs = []  # the gradient arriving at each block's output: activation gradients
for block in model.blocks:
    block.register_full_backward_hook(lambda m, g_in, g_out: outputs.append(g_out[0].flatten()))
logits = model(x)
logits.retain_grad()
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
loss.backward()
GRADIENTS = {
    "activations": torch.cat([*outputs, logits.grad.flatten()]),
    "parameters": torch.cat([p.grad.flatten() for p in model.parameters()]),
}
print(f"loss after 50 steps {loss.item():.3f}")
for name, g in GRADIENTS.items():
    g = g[g != 0].abs()
    for k in (1, 16, 256, 4096):
        h = (g / k).half()
        zero, sub = (h == 0).float().mean(), ((h != 0) & (h < 2**-14)).float().mean()
        print(f"{name:11s} k = {k:4d}: {g.numel():7,d} entries, {zero:6.1%} to zero, "
              f"{sub:6.1%} subnormal, largest {g.max() / k:.2e}")
