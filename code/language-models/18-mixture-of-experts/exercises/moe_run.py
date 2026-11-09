"""Train one model of chapter 18 with one seed: moe_run.py SPEC SEED STEPS STEM."""
import json
import sys
import time
from pathlib import Path

import torch
from lab.base_model import full_loss
from lab.corpus import load_corpus
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moe import make, train  # noqa: E402

spec, seed, steps, stem = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
corpus = load_corpus()
torch.manual_seed(seed)
model = make(spec)
start = time.perf_counter()
record = train(model, corpus, seed, steps)
seconds = time.perf_counter() - start
model.eval()
atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json({"spec": spec, "seed": seed, "steps": steps,
             "parameters": sum(p.numel() for p in model.parameters()),
             "val": full_loss(model, corpus.val), "seconds": seconds, **record},
            cache_dir() / f"{stem}.json")
