"""Train the bias-balanced MoE of chapter 18: bias_run.py SEED STEM."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import full_loss
from lab.corpus import load_corpus
from lab.gpt import init_weights
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bias import BiasBalanced  # noqa: E402
from moe import CFG, MOE, make, train  # noqa: E402

seed, stem = int(sys.argv[1]), sys.argv[2]
corpus = load_corpus()
torch.manual_seed(seed)
model = make({**MOE, "aux_coef": 0.0})
for block in model.blocks:
    block.feed_forward = BiasBalanced(CFG)
    block.feed_forward.apply(init_weights)
start = time.perf_counter()
record = train(model, corpus, seed)
seconds = time.perf_counter() - start
model.eval()
atomic_json({"seed": seed, "val": full_loss(model, corpus.val), "seconds": seconds,
             "bias": [block.feed_forward.bias.tolist() for block in model.blocks], **record},
            cache_dir() / f"{stem}.json")
