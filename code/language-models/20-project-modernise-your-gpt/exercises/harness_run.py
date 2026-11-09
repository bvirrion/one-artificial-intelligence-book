"""Train one arm of chapter 20's harness: harness_run.py CHANGES_JSON SEED RECIPE STEM."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from lab.base_model import full_loss, train_gpt
from lab.corpus import load_corpus
from lab.modern import ModernGPT
from lab.runcache import atomic_json, atomic_save, cache_dir
from lab.trainer import windows

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import RECIPES, config  # noqa: E402

changes, seed, recipe_name, stem = json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
cfg, corpus = config(changes), load_corpus()
recipe = replace(RECIPES[recipe_name], seed=seed)
torch.manual_seed(seed)
if "redraw" in changes:
    torch.rand(1)  # the null change: every initial weight is drawn one step later
model = ModernGPT(cfg)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
seconds = time.perf_counter() - start
model.eval()
subsets = []
with torch.no_grad():
    for e in range(10):  # ten fixed draws of 32 windows: what a quick evaluation would see
        g = torch.Generator().manual_seed(1000 + e)
        x, y = windows(corpus.val, torch.randint(len(corpus.val) - cfg.block_size - 1, (32,), generator=g),
                       cfg.block_size)
        subsets.append(torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json({"changes": changes, "seed": seed, "recipe": recipe_name,
             "parameters": sum(p.numel() for p in model.parameters()), "val": full_loss(model, corpus.val),
             "subsets": subsets, "seconds": seconds, "curve": history.val, "steps": history.steps},
            cache_dir() / f"{stem}.json")
