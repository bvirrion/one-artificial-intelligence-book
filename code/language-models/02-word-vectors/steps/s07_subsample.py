import re
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import load_text
from lab.runcache import atomic_save, cache_dir

words = re.findall(r"[a-z]+", load_text("base").lower())
counts = Counter(words)
vocab = [w for w, _ in counts.most_common(10_000)]
index = {w: i for i, w in enumerate(vocab)}
ids = np.array([index[w] for w in words if w in index])
freq = np.bincount(ids, minlength=len(vocab)) / len(ids)
print(f"{len(ids)} positions")

WINDOW, K, D, BATCH, STEPS, LR = 5, 5, 100, 256, 40_000, 0.05
torch.manual_seed(1)
rng = np.random.default_rng(1)
word = torch.nn.Embedding(len(vocab), D, sparse=True)
context = torch.nn.Embedding(len(vocab), D, sparse=True)
torch.nn.init.uniform_(word.weight, -0.5 / D, 0.5 / D)
torch.nn.init.zeros_(context.weight)
noise = freq**0.75
noise = rng.choice(len(vocab), size=2_000_000, p=noise / noise.sum())


def training_pairs(ids, n):
    """Random centres, each with one word from its window."""
    at = rng.integers(WINDOW, len(ids) - WINDOW, n)
    gap = rng.integers(1, WINDOW + 1, n) * rng.choice((-1, 1), n)
    return ids[at], ids[at + gap]


def train(ids, steps=STEPS, lr=LR, report=10_000):
    optimiser = torch.optim.SGD([word.weight, context.weight], lr=lr)
    running = 0.0
    for step in range(1, steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = lr * max(1 - step / steps, 1e-4)
        c, p = training_pairs(ids, BATCH)
        c, p = torch.from_numpy(c), torch.from_numpy(p)
        n = torch.from_numpy(noise[rng.integers(0, len(noise), BATCH * K)].reshape(BATCH, K))
        w = word(c)
        pos = (w * context(p)).sum(-1)
        neg = (w.unsqueeze(1) * context(n)).sum(-1)
        loss = -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        running += loss.item() / BATCH
        if step % report == 0:
            print(f"step {step:6d} loss per pair {running / report:.3f}")
            running = 0.0
    print(f"{steps * BATCH} pairs")


def neighbours(word_name, k=6):
    X = word.weight.detach().numpy()
    v = X[index[word_name]]
    scores = X @ v / (np.linalg.norm(X, axis=1) * np.linalg.norm(v) + 1e-12)
    scores[index[word_name]] = -1
    return [vocab[i] for i in np.argsort(-scores)[:k]]


T = 1e-3
keep = np.minimum(1.0, np.sqrt(T / freq[ids]))
kept = ids[rng.random(len(ids)) < keep]
print(f"subsampling keeps {len(kept)} of {len(ids)} positions")
for w in ("the", "of", "heat", "acid"):
    print(f"  {w:5} frequency {freq[index[w]]:.5f}, kept with probability {min(1.0, (T / freq[index[w]]) ** 0.5):.3f}")
train(kept)
for name in ("heat", "protein", "acid", "price", "theorem", "river"):
    print(f"{name:8} {neighbours(name)}")

atomic_save({"vocab": vocab, "word": word.weight.detach(), "context": context.weight.detach(), "freq": freq},
            cache_dir() / "lm02-sgns.pt")
