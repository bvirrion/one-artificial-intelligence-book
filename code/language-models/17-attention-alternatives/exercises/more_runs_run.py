"""more_runs_run.py SEED STEM: attention for LONG_STEPS steps, warm-up scaled to match."""
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alt import BATCH, CFG, LR, STEPS, WARMUP, AltGPT  # noqa: E402
from more_runs import LONG_STEPS  # noqa: E402

seed, stem = int(sys.argv[1]), sys.argv[2]
corpus = load_corpus()
torch.manual_seed(seed)
model = AltGPT(CFG, "attention")
recipe = TrainRecipe(steps=LONG_STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP * LONG_STEPS // STEPS,
                     seed=seed)
start = time.perf_counter()
train_gpt(model, corpus, recipe)
atomic_json({"seed": seed, "val": full_loss(model, corpus.val), "seconds": time.perf_counter() - start},
            cache_dir() / f"{stem}.json")
