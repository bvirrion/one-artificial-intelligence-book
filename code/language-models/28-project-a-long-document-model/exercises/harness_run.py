"""Train one of chapter 28's runs: harness_run.py SPEC_JSON STEM."""
import json
import sys
import time
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs, needle_loss
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import LENGTHS, weights  # noqa: E402
from project import build, documents  # noqa: E402

spec, stem = json.loads(sys.argv[1]), sys.argv[2]
kind, design, seed = spec["kind"], spec["design"], spec["seed"]
corpus = load_corpus()
torch.manual_seed(seed)
if kind == "short":
    T = spec["T"]
    model = build(design, T)

    def batch(step):
        return make_needle_docs(corpus, T, spec["batch"], seed=1000 * seed + step, split="train")

    test = make_needle_docs(corpus, T, 400, seed=98)
else:
    T = spec["L"]
    model = build(design, T)
    model.load_state_dict(weights("short", "full", seed), strict=False)  # a state space keeps its own draw

    def batch(step):
        return documents(corpus, T, spec["batch"], seed=100_000 * seed + step, split="train")

    test = documents(corpus, T, 96, seed=96)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
curve, start = [], time.perf_counter()
for step in range(1, spec["steps"] + 1):
    docs = batch(step)
    loss = needle_loss(model(docs.x), docs)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0 or step == spec["steps"]:
        curve.append([step, hits(model, test).float().mean().item(), loss.item(), time.perf_counter() - start])
        model.train()
seconds = time.perf_counter() - start
model.eval()
record = {**spec, "seconds": seconds, "curve": curve, "parameters": sum(p.numel() for p in model.parameters())}
if kind == "short":
    record["recall"] = hits(model, test).float().mean().item()
else:
    big = build(design, max(LENGTHS))
    big.load_state_dict(model.state_dict())
    big.eval()
    record["recall"] = {L: hits(big, documents(corpus, L, 300, seed=97)).float().mean().item() for L in LENGTHS}
    record["hits"] = hits(big, documents(corpus, 512, 300, seed=97)).int().tolist()
atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json(record, cache_dir() / f"{stem}.json")
