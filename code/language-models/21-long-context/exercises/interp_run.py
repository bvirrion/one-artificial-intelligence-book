"""Exercise 7's runs: interp_run.py SCALE STEM. The short model read at T = 512 with positions x SCALE, trained
100 steps of 16 needle windows; recall on the 400 test windows and prose loss past 64."""
import json
import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs, needle_loss
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import LONG, weights  # noqa: E402
from longctx import build, loss_by_position, retarget  # noqa: E402

scale, stem = float(sys.argv[1]), sys.argv[2]
corpus, T = load_corpus(), LONG["T"]
short = build("full", 64)
short.load_state_dict(weights("short"))
model = retarget(short, T, scale)
test = make_needle_docs(corpus, T, 400, seed=98)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
record = {"scale": scale, "curve": []}
for step in range(0, 101):
    if step % 25 == 0:
        prose = loss_by_position(model, corpus.val, T, n=64, seed=0)
        record["curve"].append([step, hits(model, test).float().mean().item(), prose[64:].mean().item()])
        model.train()
    if step == 100:
        break
    docs = make_needle_docs(corpus, T, LONG["batch"], seed=100000 + step + 1, split="train")
    loss = needle_loss(model(docs.x), docs)
    opt.zero_grad()
    loss.backward()
    opt.step()
atomic_json(record, cache_dir() / f"{stem}.json")
print(json.dumps(record))
