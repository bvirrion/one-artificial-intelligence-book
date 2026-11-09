"""Exercise 6: memory of three ways to keep each update's loss, in child processes: a list of detached tensors, a
preallocated tensor filled in place, and a list of numbers."""
import subprocess
import sys

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**20


def child(keep, steps=600):
    corpus = load_corpus("base")
    cfg = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
    torch.manual_seed(1)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3)
    g = torch.Generator().manual_seed(1)
    kept, buf, row = [], torch.zeros(steps), []
    for step in range(steps):
        x, y = batch(corpus.train, cfg.block_size, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if keep == "detached":
            kept.append(loss.detach())
        elif keep == "buffer":
            buf[step] = loss.detach()  # copies the value into storage allocated before the loop
        else:
            kept.append(loss.item())
        if (step + 1) % 200 == 0:
            row.append(f"{rss():6.0f}")
    print(" ".join(row))


if sys.argv[1:2] == ["child"]:
    child(sys.argv[2])
    sys.exit()
print("kept as              MiB resident at updates 200, 400, 600")
for keep in ("detached", "buffer", "number"):
    out = subprocess.run([sys.executable, __file__, "child", keep], capture_output=True, text=True, check=True)
    print(f"{keep:<20}{out.stdout.strip()}")
