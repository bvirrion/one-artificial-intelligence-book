import random
import sys

import numpy as np
import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.pipeline import PipelineConfig, Report, extract, read, run_pipeline
from lab.runcache import cache_dir
from lab.shards import read_manifest

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)  # G3's recipe: 2,048,000 tokens read
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the first 65,536 tokens come from every domain
real_val = torch.tensor([i for p in held for i in tok.encode(p + "\n\n")])[:65536]  # held-out real text


def loss_after_training(data):
    """G3 trained with the recipe on a token array; its loss on held-out real text."""
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    train_gpt(model, Corpus(tok, data, real_val), RECIPE)
    return full_loss(model, real_val)


cfg = PipelineConfig(out="pretraining-09/lab")
run_pipeline(cfg)
manifest = read_manifest(cache_dir() / cfg.out)
assert not manifest.verify()  # every shard is the file the manifest describes
shards = torch.from_numpy(np.concatenate([np.fromfile(manifest.root / s.file, dtype=np.uint16)
                                          for s in manifest.shards]).astype(np.int64))
pages = extract(read(cfg, Report()), cfg, Report())  # every extracted page, before any filter
raw = torch.tensor([i for url in sorted(pages) for i in tok.encode(pages[url] + "\n\n")])
for name, data in (("extracted pages, no filter", raw), ("the pipeline's shards", shards)):
    print(f"{name:<28}{len(data):11,d} tokens  loss on held-out real text {loss_after_training(data):.3f}")
