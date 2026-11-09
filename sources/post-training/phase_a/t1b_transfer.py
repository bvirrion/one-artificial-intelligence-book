"""Second point for t1: does the pretrained trunk help on words SFT never saw? And what does SFT cost the base skill? LoRA against full."""
import random
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
import common
from common import GPT, SCRATCH, batch_sup, load_sample, score, task

which = sys.argv[1]; secs = float(sys.argv[2])
cfg = dict(small=(64, 2, 2, 64), base=(128, 4, 4, 128))[which]
tok, ids = load_sample()
ALL = list(common.NOUNS)
# corpus words for a wider held-out set
EXTRA = "water light earth plant force energy river stone metal cloud field sugar blood heart brain ocean".split()
TRAIN_W, TEST_W = ALL[:18], ALL[18:] + EXTRA


def tasks(n, words, seed, fams=("echo", "first", "last", "plural")):
    common.NOUNS = words
    r = random.Random(seed)
    return [task(r, r.choice(fams)) for _ in range(n)]


test_seen = tasks(300, TRAIN_W, 11)
test_new = tasks(300, TEST_W, 12)
train = tasks(3000, TRAIN_W, 1)
va = ids[int(len(ids) * 0.9):]


@torch.no_grad()
def corpus_loss(m):
    T = min(m.T, 64)
    s = torch.arange(0, len(va) - T - 1, (len(va) - T - 1) // 128)[:128]
    x = torch.stack([va[j : j + T] for j in s]); y = torch.stack([va[j + 1 : j + T + 1] for j in s])
    return F.cross_entropy(m(x).reshape(-1, 528), y.reshape(-1)).item()


class LoRA(nn.Module):
    def __init__(self, lin, r=4, alpha=8):
        super().__init__()
        self.lin = lin
        for p in lin.parameters(): p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, lin.in_features) / r)
        self.B = nn.Parameter(torch.zeros(lin.out_features, r))
        self.s = alpha / r

    def forward(self, x):
        return self.lin(x) + self.s * (x @ self.A.T @ self.B.T)


def add_lora(m):
    for p in m.parameters(): p.requires_grad_(False)
    for b in m.blocks:
        b.qkv = LoRA(b.qkv); b.out = LoRA(b.out)
    return m


def run(mode, lr=1e-3):
    torch.manual_seed(3)
    m = GPT(*cfg)
    if mode != "scratch":
        m.load_state_dict(torch.load(f"{SCRATCH}/{which}.pt"))
    c0 = corpus_loss(m)
    if mode == "lora":
        add_lora(m)
    if mode == "head":
        for p in m.parameters(): p.requires_grad_(False)
        m.head.weight.requires_grad_(True)
    ps = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr)
    g = random.Random(2)
    t0 = time.time(); i = 0
    while time.time() - t0 < secs:
        x, y = batch_sup(tok, train, 16, g)
        loss = F.cross_entropy(m(x).reshape(-1, 528), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
    print(f"{mode}: trainable {sum(p.numel() for p in ps)} steps {i} loss {loss.item():.3f} seen {score(m, tok, test_seen)[0]:.2f} new-words {score(m, tok, test_new)[0]:.2f} corpus {c0:.3f}->{corpus_loss(m):.3f}", flush=True)


for mode in ("full", "scratch", "lora", "head"):
    run(mode)
