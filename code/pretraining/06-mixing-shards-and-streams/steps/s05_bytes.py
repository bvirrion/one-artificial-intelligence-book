import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import decay_groups, full_loss
from lab.chat import load_tokenizer
from lab.corpus import load_documents, load_text
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine

sys.stdout.reconfigure(line_buffering=True)
ROOT = cache_dir() / "pretraining-06" / "shards"
T, B, STEPS = 64, 16, 2000
tok = load_tokenizer()
shards = json.loads((ROOT / "manifest.json").read_text())["shards"]
held = {}
for domain, _, text in load_documents("base", "val"):
    held[domain] = held.get(domain, []) + tok.encode(text + "\n\n")
code = [p.strip() for p in load_text("code").split("\n\n\n")]
held["code"] = [i for p in code[2800:] for i in tok.encode(p + "\n\n")]
held = {d: torch.tensor(ids[:8193]) for d, ids in held.items()}  # 128 windows of each domain


def train(next_batch, steps=STEPS, every=100):
    """G3 trained on the batches next_batch() returns; every `every` steps, the mean training loss since the last
    record and each held-out domain's loss."""
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=T))
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=2e-3)
    curve, since = [], []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, 100, 2e-3)
        x, y = next_batch()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        since.append(loss.item())
        if (step + 1) % every == 0:
            losses = {d: full_loss(model, ids) for d, ids in held.items()}
            curve.append((step + 1, {"train": sum(since) / len(since), **losses}))
            since = []
    return model, curve


def in_order():
    """Windows of T + 1 tokens, shard after shard in the manifest's order, B at a time."""
    windows = (np.array(m[o:o + T + 1]) for m in (np.memmap(ROOT / s["file"], dtype=np.uint8, mode="r")
                                                   for s in shards) for o in range(0, len(m) - T - 1, T))
    while True:
        w = torch.from_numpy(np.stack([next(windows) for _ in range(B)]).astype(np.int64))
        yield w[:, :-1], w[:, 1:]


stream = in_order()
model, curve = train(lambda: next(stream), steps=600)  # the same files, read one byte per id
print(f"{'step':>5}" + "".join(f"{d:>10}" for d in curve[0][1]))
for step, losses in curve:
    print(f"{step:5d}" + "".join(f"{v:10.3f}" for v in losses.values()))
