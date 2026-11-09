"""Train one point of chapter 15's grid with one seed: grid_run.py CONFIG_JSON SEED STEM."""
import json
import sys
import time
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import Corpus, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.runcache import atomic_json, cache_dir
from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import BATCH, BLOCK, STEPS, WARMUP, merges  # noqa: E402

config, seed, stem = json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
if config["vocab"] == 512:
    corpus, vocab = load_corpus(), 528
else:
    tok = Tokenizer(merges(config["vocab"]))
    ids = {s: torch.tensor([i for _, _, text in load_documents("base", s) for i in tok.encode(text)])
           for s in ("train", "val")}
    corpus, vocab = Corpus(tok, ids["train"], ids["val"]), config["vocab"]
val_chars = sum(len(text) for _, _, text in load_documents("base", "val"))
cfg = GPTConfig(vocab, config["d"], config["heads"], config["layers"], BLOCK, config["ff_mult"])
recipe = TrainRecipe(steps=STEPS, batch_size=BATCH, lr=config["lr"], warmup=WARMUP, seed=seed)
torch.manual_seed(seed)
model = GPT(cfg)
start = time.perf_counter()
history = train_gpt(model, corpus, recipe)
seconds = time.perf_counter() - start
total = sum(p.numel() for p in model.parameters())
embedding = model.token.weight.numel() + model.position.weight.numel() + model.head.weight.numel()
atomic_json({"config": config, "seed": seed, "parameters": total, "non_embedding": total - embedding,
             "val": full_loss(model, corpus.val), "val_tokens": len(corpus.val), "val_chars": val_chars,
             "seconds": seconds, "curve": history.val}, cache_dir() / f"{stem}.json")
