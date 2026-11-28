import time

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT

torch.manual_seed(0)
model = GPT(SMALL)  # untrained: a step's time does not depend on the values of the weights
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
data = load_corpus("sample").train
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))  # T=64, B=16


def step():
    """One training step as Book 5 trains SMALL: loss, gradients, clip, AdamW."""
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


t0 = time.perf_counter()
loss = step()
t1 = time.perf_counter()
print(f"one step of small, B=16, T=64: {(t1 - t0) * 1e3:.1f} ms, loss {loss.item():.3f}")
