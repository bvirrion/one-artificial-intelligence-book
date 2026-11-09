"""Train one mixer of chapter 17 with one seed: alt_run.py KIND SEED STEM."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alt import BATCH, CFG, LR, STEPS, WARMUP, AltGPT  # noqa: E402

kind, seed, stem = sys.argv[1], int(sys.argv[2]), sys.argv[3]
corpus = load_corpus()
torch.manual_seed(seed)
model = AltGPT(CFG, kind)
recipe = TrainRecipe(steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP, seed=seed)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
seconds = time.perf_counter() - start
atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json({"kind": kind, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
             "val": full_loss(model, corpus.val), "seconds": seconds, "curve": history.val},
            cache_dir() / f"{stem}.json")
