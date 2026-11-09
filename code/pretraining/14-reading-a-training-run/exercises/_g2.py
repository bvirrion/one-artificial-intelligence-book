"""The G2 run the exercises share: the book's recipe for a number of updates, logged with lab.runlog. Every exercise
changes it through the arguments of run()."""
import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.runlog import HookStats, RunLog, read_log
from lab.schedules import warmup_cosine
from torch import nn

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
PEAK = 8e-3
LOGS = cache_dir() / "pretraining-14" / "exercises"


def cosine(step, steps):
    return warmup_cosine(step, steps, 50, PEAK, min_lr=PEAK / 10)


def run(name, seed=1, steps=1000, schedule=cosine, spikes=None, every=None, hooks_in_eval=False):
    """G2 trained for steps updates; logs loss, lr, the norm before the clip, the attention query's update ratio and
    the root mean square of its weights. every: also evaluate on 16 held-out windows (with the block hooks on in the
    evaluation if hooks_in_eval). Returns the log as arrays."""
    torch.manual_seed(seed)
    model = GPT(G2)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=PEAK)
    g, gv = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(99)
    hooks = HookStats(model)
    w = model.blocks[0].attention.query.weight
    with RunLog(LOGS / f"{name}.jsonl") as log:
        for step in range(steps):
            lr = schedule(step, steps) * (spikes or {}).get(step, 1)
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batch(corpus.train, G2.block_size, 16, g)
            hooks.on = every is not None and (step + 1) % every == 0
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            before = w.detach().clone()
            opt.step()
            metrics = {"loss": loss.item(), "lr": lr, "norm": norm,
                       "ratio": ((w.detach() - before).norm() / before.norm()).item(),
                       "rms": before.pow(2).mean().sqrt().item()}
            if hooks.on:
                train_stats = hooks.pop()
                hooks.on = hooks_in_eval
                with torch.no_grad():
                    xv, yv = batch(corpus.val, G2.block_size, 16, gv)
                    metrics["val"] = F.cross_entropy(model(xv).flatten(0, 1), yv.flatten()).item()
                metrics |= hooks.pop() or train_stats
                hooks.on = False
            log.log(step, **metrics)
    hooks.remove()
    return read_log(LOGS / f"{name}.jsonl")
