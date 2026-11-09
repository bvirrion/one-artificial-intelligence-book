import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split

BATCH, BLOCK, WIDTH, MOMENTUM, STEPS = 128, 32, 32, 0.9, 100
tok, tokens = load_sample()
train_data, _ = split(tokens)
x_probe, y_probe = global_batch(train_data, torch.Generator().manual_seed(7), 1, 512, BLOCK, 0)  # 512 fixed windows


def sharpness(model, iters=20):
    """The largest Hessian eigenvalue of the loss on the probe windows: power iteration on Hessian-vector products."""
    params = list(model.parameters())
    loss = F.cross_entropy(model(x_probe).flatten(0, 1), y_probe.flatten())
    grads = torch.autograd.grad(loss, params, create_graph=True)
    start = torch.Generator().manual_seed(3)
    v = [torch.randn(p.shape, generator=start) for p in params]
    for _ in range(iters):
        norm = torch.sqrt(sum((u * u).sum() for u in v))
        v = [u / norm for u in v]
        hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)  # H v, without forming H
        value = sum((a * b).sum() for a, b in zip(hv, v, strict=True)).item()
        v = [h.detach() for h in hv]
    return value


def limit(value):
    return 2 * (1 + MOMENTUM) / value  # heavy-ball momentum is stable on a quadratic below this rate


torch.manual_seed(0)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
start = sharpness(model)
print(f"at initialisation: sharpness {start:.3f}, stable below a rate of {limit(start):.1f}")
CHECKS = (5, 10, 30, 100)
print("rate   sharpness after steps 5, 10, 30, 100        stable below a rate of")
for rate in (0.25, 1.0, 2.0):
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=MOMENTUM)
    g = torch.Generator().manual_seed(100)
    values = []
    for step in range(1, STEPS + 1):
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKS:
            values.append(sharpness(model))
    shown = "  ".join(f"{v:6.3f}" for v in values) + "    " + "  ".join(f"{limit(v):5.1f}" for v in values)
    print(f"{rate:4.2f}   {shown}")
