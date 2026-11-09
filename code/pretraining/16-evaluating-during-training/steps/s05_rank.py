import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab.baseline import score_ladder
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import atomic_save, cache_dir
from lab.sampling import generate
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


PROMPTS = torch.stack([VAL[i:i + 16] for i in range(0, 8 * 4096, 4096)])  # eight held-out openings


def unmatched(text):
    """Closing brackets with no open bracket of their kind before them."""
    stack, bad = [], 0
    for c in text:
        if c in "([{":
            stack.append(c)
        elif c in ")]}":
            if stack and stack[-1] == {")": "(", "]": "[", "}": "{"}[c]:
                stack.pop()
            else:
                bad += 1
    return bad


def signals(model, few):
    """The cheap signals of one checkpoint: the loss on a few fixed windows; in sampled text, unmatched brackets and the
    share of distinct words; in greedy text, the share of repeated 4-grams of words."""
    texts = [corpus.tok.decode(row[16:].tolist()) for row in generate(model, PROMPTS, 192, seed=0)]
    words = [w for t in texts for w in t.split()]
    greedy = [corpus.tok.decode(row[16:].tolist()).split() for row in generate(model, PROMPTS, 192, temperature=0)]
    grams = [tuple(g[i:i + 4]) for g in greedy for i in range(len(g) - 3)]
    return {"16 windows": window_losses(model)[few].mean().item(),
            "repeated 4-grams": 1 - len(set(grams)) / len(grams),
            "unmatched per 1k chars": 1000 * sum(map(unmatched, texts)) / sum(map(len, texts)),
            "distinct words": len(set(words)) / len(words)}


paths = train("base")
few = torch.randperm((len(VAL) - 1) // G3.block_size, generator=torch.Generator().manual_seed(7))[:16]
ladder = score_ladder(corpus.train, corpus.tok.vocab_size, val=VAL)
rows, cost = [], {}
for path in paths:
    model = load(path)
    start = time.perf_counter()
    full = window_losses(model).mean().item()
    cost["full"] = time.perf_counter() - start
    start = time.perf_counter()
    rows.append({"update": int(path.stem), "full": full, **signals(model, few)})
    cost["signals"] = time.perf_counter() - start
print(f"rungs: unigram {ladder['unigram']:.3f}, bigram {ladder['bigram']:.3f}, 3-gram {ladder['3-gram']:.3f}, "
      f"back-off {ladder['backoff']:.3f}; seconds per checkpoint: all windows {cost['full']:.1f}, the signals "
      f"{cost['signals']:.1f}")
print("update   all windows  16 windows  repeated 4-grams  unmatched per 1k chars  distinct words")
for r in rows[1::2]:
    print(f"{r['update']:6d}{r['full']:13.3f}{r['16 windows']:12.3f}{r['repeated 4-grams']:18.3f}"
          f"{r['unmatched per 1k chars']:24.2f}{r['distinct words']:16.3f}")


def rank_correlation(a, b):
    """Spearman's: the correlation of the ranks. 1 when b orders the checkpoints exactly as a does."""
    ra, rb = (np.argsort(np.argsort(v)) for v in (a, b))
    return np.corrcoef(ra, rb)[0, 1]


full = [r["full"] for r in rows]
print("rank correlation with the loss on all windows, over the 20 checkpoints:", ", ".join(
    f"{key} {rank_correlation(full, [r[key] for r in rows]):+.2f}"
    for key in ("16 windows", "repeated 4-grams", "unmatched per 1k chars", "distinct words")))
