"""Train one shape of chapter 15's grid for four times its steps: long_run.py CONFIG_JSON SEED STEM."""
import json
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import BATCH, BLOCK, STEPS, WARMUP  # noqa: E402

config, seed, stem = json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
corpus = load_corpus()
cfg = GPTConfig(528, config["d"], config["heads"], config["layers"], BLOCK, config["ff_mult"])
recipe = TrainRecipe(steps=4 * STEPS, batch_size=BATCH, lr=config["lr"], warmup=4 * WARMUP, seed=seed)
torch.manual_seed(seed)
model = GPT(cfg)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
atomic_json({"config": config, "seed": seed, "val": full_loss(model, corpus.val),
             "seconds": time.perf_counter() - start, "curve": history.val}, cache_dir() / f"{stem}.json")
