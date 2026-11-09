"""Train chapter 16's model with a window (or None) for four times the steps: window_long_run.py WINDOW SEED STEM."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn import BATCH, CFG, LR, STEPS, WARMUP, build  # noqa: E402

window, seed, stem = sys.argv[1], int(sys.argv[2]), sys.argv[3]
window = None if window == "None" else int(window)
corpus = load_corpus()
torch.manual_seed(seed)
model = build(CFG, 4, window)
recipe = TrainRecipe(steps=4 * STEPS, batch_size=BATCH, lr=LR, warmup=4 * WARMUP, seed=seed)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
atomic_json({"window": window, "seed": seed, "val": full_loss(model, corpus.val),
             "seconds": time.perf_counter() - start, "curve": history.val}, cache_dir() / f"{stem}.json")
