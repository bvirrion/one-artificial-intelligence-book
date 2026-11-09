import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs, needle_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from longctx import build  # noqa: E402

corpus = load_corpus()
torch.manual_seed(1)
model = build("full", 64)  # d = 64, h = 4, N = 2, rotary positions
test = make_needle_docs(corpus, T=64, n=400, seed=98)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(1, 301):
    docs = make_needle_docs(corpus, T=64, n=32, seed=1000 + step, split="train")
    loss = needle_loss(model(docs.x), docs)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (10, 20, 30, 40, 50, 100, 200, 300):
        recall = hits(model, test).float().mean()
        model.train()
        print(f"step {step:3d}   loss {loss:.3f}   recall {recall:.3f}")
hit, back = hits(model, test), test.back
for a, b in ((0, 16), (16, 32), (32, 56)):
    band = (back >= a) & (back < b)
    recall = hit[band].float().mean()
    print(f"  needle {a:2d} to {b - 1:2d} back: recall {recall:.3f},"
          f" {band.sum():3d} windows")
