"""Short training runs of SMALL in three precisions, for chapter 6. Float32 master weights take
the AdamW update; the forward and backward run in float32, in a float16 copy of the weights, or
under bfloat16 autocast. Each backward's loss is divided by k, as for one micro-batch of a step
accumulated over k, and multiplied by a loss scale; the update divides both back out."""
import copy

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT

torch.set_num_threads(1)
DATA = load_corpus("sample").train


def warm(steps=50):
    """SMALL after `steps` plain float32 steps, its optimiser, and the next batch."""
    torch.manual_seed(0)
    model, g = GPT(SMALL), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(steps):
        x, y = batch(DATA, 64, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt.zero_grad()  # the caller's backward starts from no gradient
    return model, opt, batch(DATA, 64, 16, g)


def run(mode="float32", steps=300, k=1, scale=1.0, scaler=None, model=None, every=25):
    """Train a fresh SMALL (or `model`): [(step, loss)] every `every` steps, and the skips."""
    torch.manual_seed(0)
    master = model or GPT(SMALL)
    opt = torch.optim.AdamW(master.parameters(), lr=2e-3)
    half = copy.deepcopy(master).half() if mode == "float16" else master
    g, curve, skipped = torch.Generator().manual_seed(0), [], 0
    for step in range(1, steps + 1):
        x, y = batch(DATA, 64, 16, g)
        if half is not master:
            with torch.no_grad():
                for h, p in zip(half.parameters(), master.parameters(), strict=True):
                    h.copy_(p)  # round the master weights to float16 for this step
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mode == "bfloat16"):
            logits = half(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())  # in float32
        half.zero_grad(set_to_none=True)
        s = scaler.get_scale() if scaler else scale
        (scaler.scale(loss / k) if scaler else loss / k * s).backward()  # float16 gradients
        for p, h in zip(master.parameters(), half.parameters(), strict=True):
            p.grad = h.grad.float() * k / (1 if scaler else s)  # a scaler unscales itself
        if scaler:
            scaler.step(opt)  # unscales; skips the update if a gradient is inf or NaN
            scaler.update()  # halves the scale after a skip, doubles it after good steps
            skipped += scaler.get_scale() < s
        elif all(bool(torch.isfinite(p.grad).all()) for p in master.parameters()):
            opt.step()
        else:
            skipped += 1
        if step % every == 0:
            curve.append((step, loss.item()))
    return curve, skipped
