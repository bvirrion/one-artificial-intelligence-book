"""Memory growth of the clean loop, in phases: is what is left a leak, or a warm-up?"""
import resource

import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize()


total, last, done = 0.0, rss(), 0
for end in (1000, 3000, 6000, 12000, 24000):
    for _ in range(end - done):
        total = total + nn.functional.cross_entropy(model(x), y).item()
    print(f"steps {done:5d} to {end:5d}: {(rss() - last) / (end - done):7.1f} bytes/step")
    last, done = rss(), end
store_start = rss()
store = torch.zeros(3000, 64, 10)
print(f"array of 3000 batches of logits: {store.nbytes} bytes, memory grew {rss() - store_start} before any write")
