"""Train one pair of chapter 14's changes with one seed at the small tier's recipe: pair_run.py A+B SEED STEM."""
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from lab.base_model import TIERS, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.ddp import digest
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairs import build_pair  # noqa: E402

pair, seed, stem = tuple(sys.argv[1].split("+")), int(sys.argv[2]), sys.argv[3]
cfg, recipe = TIERS["small"]
recipe = replace(recipe, seed=seed)
corpus = load_corpus()
torch.manual_seed(recipe.seed)
model = build_pair(pair, cfg)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
seconds = time.perf_counter() - start
atomic_json({"variant": "+".join(pair), "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
             "val": full_loss(model, corpus.val), "seconds": seconds, "digest": digest(model), "curve": history.val},
            cache_dir() / f"{stem}.json")
