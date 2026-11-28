"""The project's training step: SMALL, AdamW, a batch of 16 sequences of 64 tokens, as
chapter 1 timed it. Every variant of the chapter is a `Setup` built with other options; `losses`
trains one for a number of steps from the same weights and the same batches."""
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT

torch.set_num_threads(1)
DATA = load_corpus("sample").train
T, B = 64, 16


class Setup:
    """A model, its optimiser and a step function; `model` replaces SMALL's (same weights)."""

    def __init__(self, model=None, adamw=None, autocast=False):
        torch.manual_seed(0)
        self.model = model or GPT(SMALL)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, **(adamw or {}))
        self.autocast = autocast
        self.x, self.y = batch(DATA, T, B, torch.Generator().manual_seed(0))

    def loss(self, x, y):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.autocast):
            logits = self.model(x)
        return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())

    def step(self, x=None, y=None):
        """One training step: loss, gradients, clip, AdamW. The fixed batch unless given one."""
        loss = self.loss(self.x if x is None else x, self.y if y is None else y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss


def losses(setup, steps=200):
    """The losses of `steps` steps on fresh batches, the same batches for every setup."""
    g = torch.Generator().manual_seed(1)
    return [setup.step(*batch(DATA, T, B, g)).item() for _ in range(steps)]
