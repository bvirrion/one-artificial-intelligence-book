"""contrastive_run.py STEM: the main encoder trained on as a bi-encoder (exercise 7), its recall saved as STEM.json.

300 steps of 32 training queries and their answers, each text's vector the mean of its features (retrieve.vectors,
with gradients); the loss is the cross-entropy of each query's similarities to the 32 answers, divided by a
temperature of 0.05, the true answer being the target. Then recall at 1 and 10 of chapter 5's report queries.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab.runcache import atomic_json, cache_dir  # noqa: E402
from retrieve import ANSWERS, QUERIES, REPORT, load, recall, vectors  # noqa: E402

STEPS, B, LR, TAU = 300, 32, 3e-4, 0.05
model, tok = load("encoder")
model.train()
encode = vectors.__wrapped__  # the same pooling, without torch.no_grad
train = np.array([i for i in range(len(QUERIES)) if i % 7])
opt = torch.optim.AdamW(model.parameters(), lr=LR)
g, curve, start = np.random.default_rng(2), [], time.perf_counter()
for step in range(1, STEPS + 1):
    ids = g.choice(train, B, replace=False)
    q = encode(model, tok, [QUERIES[i] for i in ids])
    a = encode(model, tok, [ANSWERS[i] for i in ids])
    loss = F.cross_entropy(q @ a.T / TAU, torch.arange(B))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        curve.append([step, loss.item()])
model.eval()
with torch.no_grad():
    passages = vectors(model, tok, ANSWERS).numpy()
    asked = vectors(model, tok, [QUERIES[i] for i in REPORT]).numpy()
at1, at10 = recall(passages, asked)
atomic_json({"curve": curve, "recall1": at1, "recall10": at10, "seconds": time.perf_counter() - start,
             "chance": float(np.log(B))}, cache_dir() / f"{sys.argv[1]}.json")
