"""Three ways an evaluation loop holds on to a graph, and the fixes. Each runs in a fresh process."""
import resource
import subprocess
import sys

import torch
from torch import nn

STEPS = 3000


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def run(case):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
    x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))
    kept, total = [], 0.0
    if case == "hook keeps the output":
        model[1].register_forward_hook(lambda m, i, o: kept.append(o))
    if case == "hook keeps o.detach()":
        model[1].register_forward_hook(lambda m, i, o: kept.append(o.detach()))
    store = torch.zeros(STEPS, 64, 10)
    start = rss()
    for i in range(STEPS):
        if case == "no_grad, total += loss":
            with torch.no_grad():
                total = total + nn.functional.cross_entropy(model(x), y)
            continue
        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        if case == "total += loss":
            total = total + loss
        elif case == "total += loss.item()":
            total = total + loss.item()
        elif case == "keep the logits":
            kept.append(out)
        elif case == "keep logits.detach()":
            kept.append(out.detach())
        elif case == "keep a preallocated copy":
            store[i] = out.detach()
    print(f"{case:24s} {(rss() - start) / STEPS:9.0f} bytes/step")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        for case in ("total += loss", "keep the logits", "hook keeps the output", "total += loss.item()",
                     "keep logits.detach()", "keep a preallocated copy", "hook keeps o.detach()",
                     "no_grad, total += loss"):
            subprocess.run([sys.executable, __file__, case], check=True)
