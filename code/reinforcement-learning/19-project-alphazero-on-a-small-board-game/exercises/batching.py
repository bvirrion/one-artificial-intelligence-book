"""Exercise 7: batch size and timeout of s12's batcher, on one core; games a second for 16 games of self-play."""
import time

import torch
from _load import load

ns = load("s12_batching.py")
torch.manual_seed(0)
net = ns["PolicyValueNet"]()
for threads, size, timeout in ((1, 1, None), (2, 2, 0.005), (4, 4, 0.005), (8, 8, 0.005), (4, 4, 0.05)):
    batcher, start = ns["Batcher"](net, size, timeout), time.monotonic()
    done, alive = ns["workers"](net, batcher, threads, 16 // threads, limit=60)
    seconds = time.monotonic() - start
    print(f"{threads} threads, batch {size}, timeout {timeout}: {done / seconds:.1f} games a second; "
          f"{len(batcher.batches)} batches")
