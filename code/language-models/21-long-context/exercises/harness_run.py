"""Train one of chapter 21's runs: harness_run.py KIND DESIGN T STEM."""
import sys
import time
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs, needle_loss
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import DEPTHS, LONG, SHORT, weights  # noqa: E402
from longctx import build, loss_by_position  # noqa: E402

kind, design, T, stem = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
corpus = load_corpus()
plan = SHORT if kind == "short" else LONG
if kind == "short":
    torch.manual_seed(plan["seed"])
    model, first = build(design, T), 1000
else:
    model, first = build(design, T), 100000
    model.load_state_dict(weights("short"), strict=False)  # a compressed design's mixing weights start as means
test = make_needle_docs(corpus, T, 400, seed=98)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
curve, start = [], time.perf_counter()
for step in range(1, plan["steps"] + 1):
    docs = make_needle_docs(corpus, T, plan["batch"], seed=first + step, split="train")
    loss = needle_loss(model(docs.x), docs)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        curve.append([step, hits(model, test).float().mean().item(), loss.item()])
        model.train()
seconds = time.perf_counter() - start
model.eval()
hit = hits(model, test)
depth = [hits(model, make_needle_docs(corpus, T, 100, seed=97, depth=d)).float().mean().item() for d in DEPTHS]
prose = loss_by_position(model, corpus.val, T, n=64, seed=0)
atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json({"kind": kind, "design": design, "T": T, "steps": plan["steps"], "batch": plan["batch"],
             "seconds": seconds, "curve": curve, "hits": hit.int().tolist(), "back": test.back.tolist(),
             "where": test.where.tolist(), "depth": depth, "prose": prose.tolist(),
             "parameters": sum(p.numel() for p in model.parameters())}, cache_dir() / f"{stem}.json")
