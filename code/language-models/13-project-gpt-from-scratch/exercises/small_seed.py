"""Train the small tier with one seed, exactly as lab.base_model does, and write the result: small_seed.py SEED STEM.

Called through lab.runcache.cached_run by steps/s08_seeds.py, so it runs once per seed, pinned, and later calls load.
"""
import sys
from dataclasses import replace

import torch
from lab.base_model import TIERS, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.ddp import digest
from lab.gpt import GPT
from lab.runcache import atomic_json, cache_dir

seed, stem = int(sys.argv[1]), sys.argv[2]
cfg, recipe = TIERS["small"]
recipe = replace(recipe, seed=seed)
corpus = load_corpus()
torch.manual_seed(recipe.seed)
model = GPT(cfg)
history = train_gpt(model, corpus, recipe)
result = {"seed": seed, "digest": digest(model), "val": full_loss(model, corpus.val), "curve": history.val}
atomic_json(result, cache_dir() / f"{stem}.json")
