"""SMALL with its GELU replaced by a hand-written gate, h * min(exp(12 h), 1). In float32 it
trains; in float16, under torch's dynamic loss scaling, exp overflows on every step."""
import torch
from lab.base_model import SMALL
from lab.gpt import GPT
from precision_runs import run


class Gate(torch.nn.Module):  # damps negative inputs, passes positive ones
    def forward(self, h):
        return h * torch.exp(12 * h).clamp(max=1.0)  # exp is inf in float16 for h > 0.92


def gated():
    torch.manual_seed(0)
    model = GPT(SMALL)
    for block in model.blocks:
        block.feed_forward[1] = Gate()
    return model


plain, _ = run("float32", steps=100, model=gated())
scaler = torch.amp.GradScaler("cpu")  # the defaults: 2^16, halve on inf, double after 2,000
half, skipped = run("float16", steps=100, model=gated(), scaler=scaler)
print(f"{'step':>5s} {'float32':>8s} {'float16, dynamic scale':>23s}")
for (step, a), (_, b) in zip(plain, half, strict=True):
    print(f"{step:5d} {a:8.3f} {b:23.3f}")
print(f"updates skipped: {skipped} of 100; final scale {scaler.get_scale():.3g}")
