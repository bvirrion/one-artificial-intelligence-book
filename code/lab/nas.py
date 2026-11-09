"""Small architecture searches of Book 10 ch. 5: a grid of small GPTs, each trained on the same compute budget.

    cfgs = space()                                  # every GPTConfig of the grid under the parameter cap
    results = trained(cfgs[:3], budget=1.0, seed=1) # [{"loss", "steps", "params"}], trained once and cached
    count_params(cfg); flops_per_token(cfg, context)

A budget of 1.0 is UNIT floating-point operations of training, counted as 6 x parameters x tokens: 200 steps of a model
of 500,000 parameters. A candidate with more parameters gets fewer steps, so every candidate costs about the same
compute, and its time follows. Training is AdamW with warmup and cosine decay to 0 over its own steps, at one learning
rate for all candidates; the loss is measured on 256 fixed validation windows of 64 tokens.

Results are cached as JSON under .lab-cache, keyed by the candidate, the budget, the seed and this file's training
code. trained() runs every missing candidate in one pinned subprocess, so its printed digits do not depend on the
caller's threads, and nothing reaches the caller's output.
"""
import inspect
import itertools
import json
import sys

import torch
import torch.nn.functional as F

from lab.base_model import decay_groups
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint
from lab.schedules import warmup_cosine
from lab.trainer import windows

VOCAB, BLOCK, BATCH, LR = 528, 64, 16, 3e-3
DIMS, HEADS, LAYERS, FF_MULTS = (64, 96, 128), (2, 4), (1, 2, 3, 4), (2, 4)
CAP = 600_000
UNIT = 6 * 500_000 * BATCH * BLOCK * 200


def count_params(cfg):
    """Parameters of lab.gpt.GPT(cfg), by formula: two tables, the blocks, the final norm and the head."""
    d, hidden = cfg.d, cfg.ff_mult * cfg.d
    block = 4 * d + 4 * d * d + (d * hidden + hidden) + (hidden * d + d)
    return cfg.vocab_size * d + cfg.block_size * d + cfg.layers * block + 2 * d + cfg.vocab_size * d


def flops_per_token(cfg, context):
    """Forward floating-point operations for one new token at a context length: 2 per multiply-add, over the
    matrices (not the token table, a lookup) and the attention scores and mix."""
    d, hidden = cfg.d, cfg.ff_mult * cfg.d
    matrices = cfg.layers * (4 * d * d + 2 * d * hidden) + cfg.vocab_size * d
    return 2 * matrices + cfg.layers * 2 * 2 * context * d


def space(cap=CAP):
    """The grid: width, heads, depth and feed-forward multiple, with a block of 64 tokens, under cap parameters."""
    out = []
    for d, h, n, m in itertools.product(DIMS, HEADS, LAYERS, FF_MULTS):
        cfg = GPTConfig(VOCAB, d, h, n, BLOCK, m)
        if count_params(cfg) <= cap:
            out.append(cfg)
    return out


def steps_for(cfg, budget):
    return max(1, round(budget * UNIT / (6 * count_params(cfg) * BATCH * BLOCK)))


def train_one(cfg, budget, seed, corpus):
    """Train a fresh GPT(cfg) from seed on budget x UNIT operations; its validation loss."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    steps = steps_for(cfg, budget)
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, max(1, steps // 10), LR)
        x, y = batch(corpus.train, BLOCK, BATCH, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return {"loss": validation_loss(model, corpus.val), "steps": steps, "params": count_params(cfg)}


@torch.no_grad()
def validation_loss(model, val, n=256):
    g = torch.Generator().manual_seed(1234)
    x, y = windows(val, torch.randint(len(val) - BLOCK - 1, (n,), generator=g), BLOCK)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


def _key(cfg, budget, seed):
    code = [inspect.getsource(f) for f in (train_one, validation_loss, count_params, steps_for)]
    return "inf05-" + fingerprint(code, (VOCAB, BLOCK, BATCH, LR, UNIT), tuple(vars(cfg).values()), budget, seed,
                                  torch.__version__)


def trained(cfgs, budget=1.0, seed=1):
    """Each candidate's {"loss", "steps", "params"} after training on the budget, from the cache or trained now."""
    keys = [_key(cfg, budget, seed) for cfg in cfgs]
    missing = [(k, cfg) for k, cfg in zip(keys, cfgs, strict=True) if not (cache_dir() / f"{k}.json").exists()]
    if missing:
        spec = json.dumps({"budget": budget, "seed": seed,
                           "runs": [[k, list(vars(cfg).values())] for k, cfg in dict(missing).items()]})
        cached_run("inf05-batch-" + fingerprint(spec), [sys.executable, "-m", "lab.nas", spec], outputs=(".json",))
    return [json.loads((cache_dir() / f"{k}.json").read_text(encoding="utf8")) for k in keys]


def _worker(text):
    spec = json.loads(text)
    torch.set_num_threads(1)
    corpus = load_corpus("base")
    for key, values in spec["runs"]:
        atomic_json(train_one(GPTConfig(*values), spec["budget"], spec["seed"], corpus), cache_dir() / f"{key}.json")
    atomic_json({"done": len(spec["runs"])}, cache_dir() / f"inf05-batch-{fingerprint(text)}.json")


if __name__ == "__main__":
    _worker(sys.argv[1])
