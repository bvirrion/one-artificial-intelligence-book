import collections
import copy

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

BATCH, BLOCK, WIDTH, STEPS = 32, 32, 32, 300
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def train(delay, rate, momentum, seed=0):
    """SGD with momentum in one process, where every step applies a gradient computed at the weights of `delay` steps
    before: what a worker of an asynchronous run delivers. The validation loss, or nan if the run diverged."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    then = copy.deepcopy(model)  # the stale copy, where gradients are computed
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=momentum)
    g = torch.Generator().manual_seed(100 + seed)
    kept = collections.deque(maxlen=delay + 1)  # the weights of the last delay + 1 steps
    for _ in range(STEPS):
        kept.append([p.detach().clone() for p in model.parameters()])
        with torch.no_grad():
            for q, w in zip(then.parameters(), kept[0], strict=True):  # kept[0]: `delay` steps ago, or the start
                q.copy_(w)
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        loss = F.cross_entropy(then(x).flatten(0, 1), y.flatten())
        if not loss.isfinite():
            return float("nan")
        for p, grad in zip(model.parameters(), torch.autograd.grad(loss, list(then.parameters())), strict=True):
            p.grad = grad
        opt.step()
    val = evaluate(model, val_data, BLOCK)[0]
    return val if val < 100 else float("nan")


DELAYS = (0, 1, 2, 4, 8, 16, 32)
print("momentum  rate   delay " + "  ".join(f"{d:5d}" for d in DELAYS) + "   largest delay that trained")
for momentum, rate in ((0.9, 1.0), (0.9, 0.25), (0.9, 0.0625), (0.0, 4.0), (0.0, 2.0), (0.0, 1.0)):
    losses = [train(d, rate, momentum) for d in DELAYS]
    largest = max(d for d, v in zip(DELAYS, losses, strict=True) if v == v)
    print(f"{momentum:8.1f}  {rate:6.4f}       " + "  ".join(f"{v:5.3f}" for v in losses) + f"   {largest:5d}")
