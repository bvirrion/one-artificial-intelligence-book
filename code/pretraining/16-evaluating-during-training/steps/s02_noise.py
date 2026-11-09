import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import atomic_save, cache_dir
from lab.schedules import warmup_cosine
from lab.trainer import windows
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that every stretch of the held-out tokens mixes the domains
VAL = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
STEPS, WARMUP, PEAK, EVERY = 2000, 100, 8e-3, 100
CKPT = cache_dir() / "pretraining-16"


def train(name, data=corpus.train, seed=1):
    """G3 for 2,000 updates of the book's recipe on data, keeping the weights every 100 updates. Returns their
    paths; a run whose weights are all kept already is not trained again."""
    paths = [CKPT / name / f"{step}.pt" for step in range(EVERY, STEPS + 1, EVERY)]
    if all(p.exists() for p in paths):
        return paths
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = GPT(G3)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=PEAK)
    g = torch.Generator().manual_seed(seed)
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, STEPS, WARMUP, PEAK, min_lr=PEAK / 10)
        x, y = batch(data, G3.block_size, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % EVERY == 0:
            atomic_save(model.state_dict(), paths[step // EVERY])
    return paths


def load(path):
    model = GPT(G3)
    model.load_state_dict(torch.load(path))
    return model.eval()


@torch.no_grad()
def window_losses(model, data=VAL):
    """The loss of each window of data, the windows laid side by side: one number per 64 tokens."""
    T = G3.block_size
    starts = torch.arange((len(data) - 1) // T) * T
    out = []
    for i in range(0, len(starts), 256):
        x, y = windows(data, starts[i:i + 256], T)
        out.append(F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").mean(1))
    return torch.cat(out)


paths = train("base")
losses = window_losses(load(paths[-1])).numpy()
N, full = len(losses), losses.mean()
rng = np.random.default_rng(0)
print(f"all {N} windows: loss {full:.4f}; one window's loss has a standard deviation of {losses.std():.3f}")
print("windows   spread of the estimate over 500 draws   predicted   largest error")
for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
    means = np.array([losses[rng.choice(N, n, replace=False)].mean() for _ in range(500)])
    predicted = losses.std() / np.sqrt(n) * np.sqrt(1 - n / N)  # sampling without replacement from N
    print(f"{n:7d}{means.std():22.4f}{predicted:24.4f}{np.abs(means - full).max():15.4f}")
