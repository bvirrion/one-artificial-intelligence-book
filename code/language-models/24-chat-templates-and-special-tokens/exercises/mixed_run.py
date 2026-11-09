"""mixed_run.py STEM: exercise 7, the chat model trained on dialogues rendered with the space
before each message's text half of the time, chosen per dialogue, and without it otherwise;
served both ways on the 512 test dialogues. Saved as STEM.json.

Everything else is the main run's: SMALL from scratch, seed 1, 1,500 steps of 64 dialogues,
AdamW at 2e-3, the loss on every position but the padding.
"""
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialogues import make  # noqa: E402
from serve import accuracy  # noqa: E402
from template import render  # noqa: E402

stem, PAD, B = sys.argv[1], SPECIALS["pad"], 64
tok = load_tokenizer()
coin = random.Random(4)
data = [render(tok, m, space=coin.random() < 0.5) for m in make(4096, seed=1)]
torch.manual_seed(1)
model = GPT(SMALL)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
g, start = torch.Generator().manual_seed(2), time.perf_counter()
for _ in range(1500):
    rows = [data[i] for i in torch.randint(len(data), (B,), generator=g).tolist()]
    n = max(len(r) for r in rows)
    x = torch.tensor([r + [PAD] * (n - len(r)) for r in rows])
    loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), ignore_index=PAD)
    opt.zero_grad()
    loss.backward()
    opt.step()
model.eval()
test = make(512, seed=2)
record = {"seconds": time.perf_counter() - start,
          "without": accuracy(model, tok, test), "with": accuracy(model, tok, test, space=True)}
atomic_json(record, (cache_dir() / stem).with_suffix(".json"))
