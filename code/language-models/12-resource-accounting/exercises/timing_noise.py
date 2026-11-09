"""Exercise 5: the same step timed in five trials of ten steps, on this laptop."""
import time

import torch
import torch.nn.functional as F
from lab.base_model import BASE
from lab.gpt import GPT

torch.manual_seed(0)
model = GPT(BASE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randint(BASE.vocab_size, (8, 128))
medians = []
for trial in range(5):
    times = []
    for _ in range(12):
        start = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), x.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(1000 * (time.perf_counter() - start))
    medians.append(sorted(times[2:])[5])
    print(f"laptop, trial {trial}: median {medians[-1]:.1f} ms, fastest {min(times[2:]):.1f}, "
          f"slowest {max(times[2:]):.1f}")
spread = max(medians) - min(medians)
print(f"spread of the medians: {spread:.1f} ms, {spread / min(medians):.0%}")
