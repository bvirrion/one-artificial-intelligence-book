import random
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.runlog import RunLog, read_log
from lab.schedules import warmup_cosine
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:16384]
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
STEPS, WARMUP, PEAK = 1000, 50, 8e-3
LOGS = cache_dir() / "pretraining-15"


@dataclass
class Fault:
    """A fault planted in a run. Each field changes one thing; the defaults change nothing."""
    batch: object = None  # (step, x, y) -> (x, y): what the update trains on
    lr: object = None  # (step, lr) -> lr: the rate the update uses
    params: object = None  # model -> the parameters the optimiser is given
    clip: float | None = 1.0  # None: no clip
    guard: bool = False  # skip an update whose loss or gradient norm is not finite
    setup: object = None  # model -> None: called once the model is built, to attach hooks


PAD = corpus.tok.vocab_size - 1  # a reserved token the text never holds


def window_mean_loss(logits, y):
    """The loss of each window over its tokens that are not padding, then the mean over windows."""
    keep = (y != PAD).float()
    per_token = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(keep)
    return ((per_token * keep).sum(1) / keep.sum(1)).mean()


def ratio(params, before):
    """The size of the update over the size of the weights, for a list of parameters."""
    delta = torch.cat([(p.detach() - b).flatten() for p, b in zip(params, before, strict=True)])
    return (delta.norm() / torch.cat([b.flatten() for b in before]).norm()).item()


def run_broken(name, fault=None, seed=1):
    """G3 for 1,000 updates of the book's recipe with fault planted; logs every update. Returns the log."""
    fault = fault or Fault()
    torch.manual_seed(seed)
    model = GPT(G3)
    if fault.setup:
        fault.setup(model)
    trained = {id(p) for p in (fault.params(model) if fault.params else model.parameters())}
    groups = [{**gr, "params": [p for p in gr["params"] if id(p) in trained]} for gr in param_groups(model, 0.1)]
    opt = torch.optim.AdamW(groups, lr=PEAK)
    blocks = [[p for n, p in model.named_parameters() if n.startswith(f"blocks.{i}.")] for i in range(G3.layers)]
    g = torch.Generator().manual_seed(seed)
    skipped = 0
    with RunLog(LOGS / f"{name}.jsonl") as log:
        for step in range(STEPS):
            lr = warmup_cosine(step, STEPS, WARMUP, PEAK, min_lr=PEAK / 10)
            lr = fault.lr(step, lr) if fault.lr else lr
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batch(corpus.train, G3.block_size, 16, g)
            x, y = fault.batch(step, x, y) if fault.batch else (x, y)
            loss = window_mean_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            params = [p for p in model.parameters() if p.grad is not None]
            norm = (nn.utils.clip_grad_norm_(params, fault.clip) if fault.clip else
                    torch.cat([p.grad.flatten() for p in params]).norm()).item()
            before = [[p.detach().clone() for p in ps] for ps in blocks]
            if fault.guard and not (np.isfinite(loss.item()) and np.isfinite(norm)):
                skipped += 1
            else:
                opt.step()
            metrics = {"loss": loss.item(), "lr": lr, "norm": norm, "skipped": skipped,
                       **{f"ratio{i}": ratio(ps, b) for i, (ps, b) in enumerate(zip(blocks, before, strict=True))}}
            if (step + 1) % 100 == 0:
                metrics["val"] = full_loss(model, real_val)
            log.log(step, **metrics)
    return read_log(LOGS / f"{name}.jsonl")


def summary(name, log):
    """The run's charts in numbers: every 100 updates the median training loss, norm and update ratio of each block
    over the last 100, leaving out values that are not finite, as a chart does; the held-out loss; then
    the non-finite losses and the skipped updates."""
    def every(key):
        return " ".join(f"{np.nanmedian(log[key][i:i + 100]):.3g}" for i in range(0, STEPS, 100))
    print(f"{name}: loss {every('loss')}")
    print(f"{name}: norm {every('norm')}")
    print(f"{name}: ratio, block 0 {every('ratio0')}")
    print(f"{name}: ratio, block 1 {every('ratio1')}")
    print(f"{name}: held-out " + " ".join(f"{v:.3f}" for v in log["val"][99::100]))
    print(f"{name}: {int((~np.isfinite(log['loss'])).sum())} non-finite losses, {int(log['skipped'][-1])} skipped")


def corrupt_shard(step, x, y):
    """From update 300, the stream reads a corrupt shard too: each window is all padding with probability 0.002."""
    if step >= 300:
        empty = torch.rand(len(x), generator=torch.Generator().manual_seed(step)) < 0.002
        x, y = x.clone(), y.clone()
        x[empty], y[empty] = PAD, PAD
    return x, y


class FirstNonFinite:
    """Forward hooks on every module that note the first output with a value that is not finite, and where."""

    def __init__(self):
        self.step, self.found = 0, None

    def batch(self, step, x, y):  # called at every update, before the forward pass: keeps the update's number
        self.step = step
        return corrupt_shard(step, x, y)

    def setup(self, model):
        for name, module in model.named_modules():
            module.register_forward_hook(self.hook(name or "model"))

    def hook(self, name):
        def check(module, inputs, output):
            if self.found is None and torch.is_tensor(output) and not torch.isfinite(output).all():
                self.found = (self.step + 1, name)
        return check


watch = FirstNonFinite()
log = run_broken("nan", Fault(batch=watch.batch, setup=watch.setup))
first = int(np.argmax(~np.isfinite(log["loss"])))
print(f"first non-finite loss: update {first + 1}, after {log['loss'][first - 1]:.3f}; "
      f"non-finite losses from there to the end: {int((~np.isfinite(log['loss'][first:])).sum())} of {STEPS - first}")
print(f"first non-finite output of a module: update {watch.found[0]}, module {watch.found[1]}")
