"""Train one attention variant of chapter 16 with one seed: attn_run.py GROUPS WINDOW SEED STEM."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn import BATCH, CFG, LR, STEPS, WARMUP, build  # noqa: E402

groups, window, seed, stem = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
window = None if window == "None" else int(window)
corpus = load_corpus()
torch.manual_seed(seed)
model = build(CFG, groups, window)
recipe = TrainRecipe(steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP, seed=seed)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
atomic_json({"groups": groups, "window": window, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
             "val": full_loss(model, corpus.val), "seconds": time.perf_counter() - start, "curve": history.val},
            cache_dir() / f"{stem}.json")
