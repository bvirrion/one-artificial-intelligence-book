"""Train one of chapter 26's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from lab.base_model import SMALL, TIERS, full_loss, train_gpt
from lab.chat import MERGES
from lab.corpus import Corpus
from lab.gpt import GPT
from lab.runcache import atomic_json, atomic_save, cache_dir
from lab.tokenizer import Tokenizer, train

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arith import stream  # noqa: E402
from codedata import split  # noqa: E402

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
out = cache_dir() / stem
start, recipe = time.perf_counter(), TIERS["small"][1]

if kind == "code":
    text, held = split()
    merges = train(text, 512) if options["tokeniser"] == "code" else None
    tok = Tokenizer(merges) if merges else Tokenizer.load(MERGES)
    data = Corpus(tok, torch.tensor(tok.encode(text)), torch.tensor(tok.encode(held)))
    extra = {"merges": merges, "chars_per_token": len(held) / len(data.val)}
else:
    data = Corpus(None, torch.tensor(stream(200_000, options["form"], seed=1)),
                  torch.tensor(stream(5_000, options["form"], seed=2)))
    recipe = replace(recipe, steps=options["steps"], eval_every=options["steps"],
                     seed=options["seed"])
    extra = {}

torch.manual_seed(recipe.seed)
model = GPT(SMALL)
history = train_gpt(model, data, recipe)
atomic_save(model.state_dict(), out.with_suffix(".pt"))
record = {**options, **extra, "train_tokens": len(data.train), "val_tokens": len(data.val),
          "val": full_loss(model, data.val), "curve": history.__dict__,
          "seconds": time.perf_counter() - start}
atomic_json(record, out.with_suffix(".json"))
