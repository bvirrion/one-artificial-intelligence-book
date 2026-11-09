"""How far does SFT move a tiny base model in a minute? Base-derived against from scratch; data size; full against LoRA-like."""
import random
import sys
import time
import torch
from torch.nn import functional as F
from common import GPT, SCRATCH, batch_sup, load_sample, score, task, render, sample

which = sys.argv[1]
cfg = dict(small=(64, 2, 2, 64), base=(128, 4, 4, 128))[which]
tok, _ = load_sample()
rng = random.Random(0)
test = [task(rng) for _ in range(300)]


def run(pre, n, secs, lr=1e-3):
    torch.manual_seed(3)
    m = GPT(*cfg)
    if pre:
        m.load_state_dict(torch.load(f"{SCRATCH}/{which}.pt"))
    r = random.Random(1)
    train = [task(r) for _ in range(n)]
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    g = random.Random(2)
    t0 = time.time(); i = 0
    while time.time() - t0 < secs:
        x, y = batch_sup(tok, train, 16, g)
        loss = F.cross_entropy(m(x).reshape(-1, 528), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
    return m, i, loss.item()


m0 = GPT(*cfg)
m0.load_state_dict(torch.load(f"{SCRATCH}/{which}.pt"))
print("base before SFT", score(m0, tok, test))
out = sample(m0, [render(tok, "What is 4 + 5?")] * 3, 30)
for o in out.tolist():
    print(repr(tok.decode([t for t in o if t < 512])))
secs = float(sys.argv[2])
for pre in (True, False):
    for n in (30, 300, 3000):
        m, i, l = run(pre, n, secs)
        print(f"pre={pre} n={n} steps={i} loss={l:.3f}", score(m, tok, test), flush=True)
