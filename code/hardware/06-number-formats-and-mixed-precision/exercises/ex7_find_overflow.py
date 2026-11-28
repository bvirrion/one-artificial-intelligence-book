"""Find the operator behind s11's skipped steps: train s11's gated SMALL 20 steps in float32,
copy it to float16, and let a backward hook on every module report the modules whose gradient,
flowing back, holds an inf or a NaN."""
import copy
import warnings

import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch
from lab.gpt import GPT
from precision_runs import DATA, run

warnings.filterwarnings("ignore", message="Full backward hook")


class Gate(torch.nn.Module):  # s11's gate
    def forward(self, h):
        return h * torch.exp(12 * h).clamp(max=1.0)


torch.manual_seed(0)
master = GPT(SMALL)
for block in master.blocks:
    block.feed_forward[1] = Gate()
run("float32", steps=20, model=master)  # trains `master` in place
model = copy.deepcopy(master).half()
found = []


def check(name):
    def hook(module, grad_input, grad_output):
        for kind, grads in (("output", grad_output), ("input", grad_input)):
            if any(t is not None and not torch.isfinite(t).all() for t in grads):
                found.append(f"{name} ({type(module).__name__}), gradient at its {kind}")
                return
    return hook


for name, module in model.named_modules():
    if name:
        module.register_full_backward_hook(check(name))
x, y = batch(DATA, 64, 16, torch.Generator().manual_seed(0))
loss = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten())
(loss * 2.0**16).backward()
print(f"loss {loss.item():.3f}, finite; modules with a bad gradient, in the order the backward "
      f"reached them:")
for line in found[:4]:
    print("  " + line)
