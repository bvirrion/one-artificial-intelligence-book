import statistics
import time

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
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))  # T=64, B=16
phases = {"forward and loss": [], "backward": [], "clip": [], "AdamW": []}


def step():
    """One training step, each phase timed into `phases`."""
    t0 = time.perf_counter()
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    t1 = time.perf_counter()
    opt.zero_grad()
    loss.backward()
    t2 = time.perf_counter()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    t3 = time.perf_counter()
    opt.step()
    t4 = time.perf_counter()
    for name, dt in zip(phases, (t1 - t0, t2 - t1, t3 - t2, t4 - t3), strict=True):
        phases[name].append(dt)
    return loss


t = measure(step, repeat=30, warmup=5)
medians = {name: statistics.median(v[5:]) for name, v in phases.items()}  # the timed 30
for name, m in medians.items():
    print(f"{name:18s} {m * 1e3:5.1f} ms  {m / sum(medians.values()):4.0%}")
print(f"{'whole step':18s} {t.median * 1e3:5.1f} ms")
