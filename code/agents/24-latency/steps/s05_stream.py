import time

import torch
from lab.base_model import base_model

model, tok = base_model("base")  # the lab's BASE: a reply long enough to be worth streaming
model.eval()
ids = tok.encode("The parcel left the warehouse on")
start, arrived = time.perf_counter(), []
with torch.no_grad():
    for _ in range(60):  # one token a forward pass, each shown as soon as it is chosen
        ids.append(int(model(torch.tensor([ids[-128:]]))[0, -1].argmax()))
        arrived.append(time.perf_counter() - start)
print("text:", tok.decode(ids)[:88])
first, last = arrived[0], arrived[-1]
print(f"first token after {1000 * first:.1f} ms; all 60 after {1000 * last:.1f} ms")
print(f"streamed, the reader waits {first / last:.3f} of the time for the first word")
gaps = sorted(b - a for a, b in zip(arrived, arrived[1:], strict=False))
print(f"between tokens: median {1000 * gaps[29]:.1f} ms, slowest {1000 * gaps[-1]:.1f} ms")
