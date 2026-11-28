import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import measure

torch.manual_seed(0)
model = GPT(SMALL)  # untrained: a step's time does not depend on the values of the weights
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
data = load_corpus("sample").train


def step_at(B, T=64):
    """A training step on a fixed batch of B windows of T tokens."""
    x, y = batch(data, T, B, torch.Generator().manual_seed(0))

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return step


sizes, times = [1, 2, 4, 8, 16, 32, 64], []
for B in sizes:
    times.append(measure(step_at(B), repeat=15, warmup=3).median)
    t = times[-1]
    print(f"B={B:3d}  {t * 1e3:6.1f} ms a step  {t / (64 * B) * 1e6:6.2f} us a token")
b, a = np.polyfit(sizes, times, 1)  # least squares: time = a + b B
print(f"fit: {a * 1e3:.2f} ms + {b * 1e3:.2f} ms x B")
print(f"the fixed part: {a / times[4]:.0%} of a step at B=16, {a / times[0]:.0%} at B=1")
