"""rope_window_run.py WINDOW SEED STEM: chapter 9's rotary-position GPT at chapter 16's shape, optionally windowed."""
import sys
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.modern import band_mask
from lab.runcache import atomic_json, cache_dir

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "09-position" / "exercises"))
from attn import BATCH, CFG, LR, STEPS, WARMUP  # noqa: E402
from positions import Rope  # noqa: E402

window, seed, stem = sys.argv[1], int(sys.argv[2]), sys.argv[3]
window = None if window == "None" else int(window)
corpus = load_corpus()
torch.manual_seed(seed)
model = Rope(CFG)
for block in model.blocks:
    block.attention.future = band_mask(CFG.block_size, window)
train_gpt(model, corpus, TrainRecipe(steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP, seed=seed))
atomic_json({"window": window, "seed": seed, "val": full_loss(model, corpus.val)}, cache_dir() / f"{stem}.json")
