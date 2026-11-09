"""Train one of chapter 27's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from lab.base_model import SMALL, TIERS, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus
from lab.gpt import GPT
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import model  # noqa: E402
from world import corpus  # noqa: E402

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
out = cache_dir() / stem
start, tok = time.perf_counter(), load_tokenizer()
early = torch.tensor(tok.encode(corpus("early")))
held = torch.tensor(tok.encode(corpus("early", seed=4)))[:20_000]
recipe = replace(TIERS["small"][1], steps=options["steps"])

if kind == "world":
    torch.manual_seed(recipe.seed)
    net, data = GPT(SMALL), Corpus(tok, early, held)
else:
    late = torch.tensor(tok.encode(corpus("late")))
    if options["mix"] == "replay":  # as many early tokens as late ones, in windows of 64
        n = len(late) // 64 * 64
        pick = torch.randperm(len(early) // 64, generator=torch.Generator().manual_seed(5))
        windows = early[: len(early) // 64 * 64].view(-1, 64)[pick][: n // 64]
        late = torch.cat([late[:n], windows.flatten()])
    net, data = model("world"), Corpus(tok, late, held)
    net.train()
    recipe = replace(recipe, warmup=min(recipe.warmup, options["steps"] // 10),
                     lr=recipe.lr / 4, eval_every=options["steps"])
history = train_gpt(net, data, recipe)
atomic_save(net.state_dict(), out.with_suffix(".pt"))
record = {**options, "train_tokens": len(data.train), "val": full_loss(net.eval(), held),
          "curve": history.__dict__, "seconds": time.perf_counter() - start}
atomic_json(record, out.with_suffix(".json"))
