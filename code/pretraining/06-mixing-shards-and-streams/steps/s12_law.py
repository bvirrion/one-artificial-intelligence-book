import itertools
import json
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import decay_groups, full_loss
from lab.chat import load_tokenizer
from lab.corpus import load_documents, load_text
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from scipy.optimize import curve_fit

sys.stdout.reconfigure(line_buffering=True)
ROOT = cache_dir() / "pretraining-06" / "shards"
T, B, STEPS = 64, 16, 2000
tok = load_tokenizer()
shards = json.loads((ROOT / "manifest.json").read_text())["shards"]
sizes = Counter()
for s in shards:
    sizes[s["domain"]] += s["tokens"]
books = sum(n for d, n in sizes.items() if d != "code")
WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}  # code up-weighted
held = {}
for domain, _, text in load_documents("base", "val"):
    held[domain] = held.get(domain, []) + tok.encode(text + "\n\n")
code = [p.strip() for p in load_text("code").split("\n\n\n")]
held["code"] = [i for p in code[2800:] for i in tok.encode(p + "\n\n")]
held = {d: torch.tensor(ids[:8193]) for d, ids in held.items()}  # 128 windows of each domain


def train(next_batch, steps=STEPS, every=100):
    """G3 trained on the batches next_batch() returns; every `every` steps, the mean training loss since the last
    record and each held-out domain's loss."""
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=T))
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=2e-3)
    curve, since = [], []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, 100, 2e-3)
        x, y = next_batch()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        since.append(loss.item())
        if (step + 1) % every == 0:
            losses = {d: full_loss(model, ids) for d, ids in held.items()}
            curve.append((step + 1, {"train": sum(since) / len(since), **losses}))
            since = []
    return model, curve


def domain_windows(domain, seed):
    """A domain's windows for ever: each of its epochs reads its shards in a new random order."""
    files = [s["file"] for s in shards if s["domain"] == domain]
    for epoch in itertools.count():
        for i in np.random.default_rng([*seed, epoch]).permutation(len(files)):
            m = np.memmap(ROOT / files[i], dtype=np.uint16, mode="r")
            for offset in range(0, len(m) - T - 1, T):
                yield np.array(m[offset:offset + T + 1])


def mixture(weights, seed=0):
    """Pick a domain by its weight for each window. A domain that runs out is dropped; the rest share its weight."""
    rng = np.random.default_rng(seed)
    streams = {d: domain_windows(d, [seed, k]) for k, d in enumerate(weights)}
    while streams:
        names = list(streams)
        p = np.array([weights[d] for d in names])
        d = names[rng.choice(len(names), p=p / p.sum())]
        try:
            yield d, next(streams[d])
        except StopIteration:
            del streams[d]


def next_batch():
    w = torch.from_numpy(np.stack([next(stream)[1] for _ in range(B)]).astype(np.int64))
    return w[:, :-1], w[:, 1:]


def law(w, c, k, t):
    """A data-mixing law for one weight: L(w) = c + k exp(t w)."""
    return c + k * np.exp(t * w)


results = {}
for code in (0.0, 0.05, 0.1, 0.2, 0.4, 0.3):  # five to fit, and one to predict
    weights = {d: (1 - code) * n / books for d, n in sizes.items() if d != "code"} | {"code": code}
    stream = mixture({d: w for d, w in weights.items() if w > 0})
    losses = train(next_batch, every=STEPS)[1][-1][1]
    results[code] = (losses["code"], np.mean([v for d, v in losses.items() if d not in ("train", "code")]))
    print(f"code weight {code:4.2f}: code {results[code][0]:.3f}, the six book domains {results[code][1]:.3f}")
for label, grid in (("five points", [0.0, 0.05, 0.1, 0.2, 0.4]), ("without 0.0", [0.05, 0.1, 0.2, 0.4])):
    for i, name in enumerate(("code", "books")):
        p, _ = curve_fit(law, grid, [results[w][i] for w in grid], p0=(3.3, 1.0, -5.0), maxfev=20000)
        print(f"{label}, {name}: L(w) = {p[0]:.3f} {'+-'[int(p[1] < 0)]} {abs(p[1]):.3f} exp({p[2]:.2f} w);"
              f" L(0.3) = {law(0.3, *p):.3f}, measured {results[0.3][i]:.3f};"
              f" L(0) = {law(0.0, *p):.3f}, measured {results[0.0][i]:.3f}")
