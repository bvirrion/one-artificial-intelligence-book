"""The gradients of one training step with the joins at zero: which weights get any."""
import _path  # noqa: F401
import torch
from lab.denoisers import take
from lab.diffusion import diffusion_loss
from s01_layout import layouts
from s02_control import Controlled
from s02_text_model import captions_to_context
from s04_control_train import TRAIN
from s04_train import SCHEDULE, trained

model, g = Controlled(trained()), torch.Generator().manual_seed(0)
i = torch.arange(32)
model.layout = layouts(TRAIN)[i]
loss = diffusion_loss(model, SCHEDULE, TRAIN.images[i] * 2 - 1, g,
                      cond=take(captions_to_context(TRAIN.captions), i), target="v")
loss.backward()
for name, part in (("joins", model.branch.joins), ("hint", model.branch.hint),
                   ("copied blocks", model.branch.down), ("frozen model", model.base)):
    grads = [p.grad.abs().max() for p in part.parameters() if p.grad is not None]
    print(f"{name:13}: largest gradient {max(grads) if grads else 0:.2e}")
