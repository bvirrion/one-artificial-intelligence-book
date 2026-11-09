"""Train one probe of chapter 18: probes_run.py KIND SEED STEM, KIND frozen or switch."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import full_loss
from lab.corpus import load_corpus
from lab.gpt import init_weights
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moe import CFG, MOE, make, train  # noqa: E402
from probes import SwitchFeedForward  # noqa: E402

kind, seed, stem = sys.argv[1], int(sys.argv[2]), sys.argv[3]
corpus = load_corpus()
torch.manual_seed(seed)
if kind == "frozen":
    model = make({**MOE, "aux_coef": 0.0})
    for block in model.blocks:
        block.feed_forward.router.weight.requires_grad_(False)
else:
    model = make({**MOE, "top_k": 1})
    for block in model.blocks:
        block.feed_forward = SwitchFeedForward(CFG, 16, 1, 0.01)
        block.feed_forward.apply(init_weights)
start = time.perf_counter()
record = train(model, corpus, seed)
seconds = time.perf_counter() - start
model.eval()
atomic_json({"kind": kind, "seed": seed,
             "parameters": sum(p.numel() for p in model.parameters()),
             "val": full_loss(model, corpus.val),
             "seconds": seconds, **record}, cache_dir() / f"{stem}.json")
