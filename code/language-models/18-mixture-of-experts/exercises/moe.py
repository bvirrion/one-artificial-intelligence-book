"""Chapter 18's models and runs: the lab's GPT at d = 64, h = 4, N = 2, T = 64 with a
mixture of experts in place of each block's feed-forward network, trained with chapter
15's grid recipe on the base corpus, plus the routers' balancing loss.

run(seed, **spec) is cached (lab.runcache): the record as JSON and the weights as .pt,
kept locally and never published.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import modern
from lab.base_model import decay_groups, recipe_lr
from lab.corpus import batch
from lab.gpt import GPT, GPTConfig, init_weights
from lab.modern import MoEFeedForward
from lab.runcache import ROOT, cached_run, fingerprint
from lab.trainer import evaluate

HERE = Path(__file__).resolve().parent
CFG = GPTConfig(528, 64, 4, 2, 64)
STEPS, BATCH, LR, WARMUP, EVERY = 1500, 16, 2e-3, 100, 25
DENSE = {"ff_mult": 4}  # the lab's block: a hidden layer of 4d = 256
MOE = {"experts": 16, "top_k": 2, "aux_coef": 0.01}  # 16 experts of 128, two per token


class Noisy(torch.nn.Module):
    """A router whose logits get Gaussian noise of a fixed size while training."""

    def __init__(self, router, std):
        super().__init__()
        self.router, self.std = router, std

    def forward(self, x):
        logits = self.router(x)
        return logits + self.std * torch.randn_like(logits) if self.training else logits


class MoEGPT(GPT):
    """The lab's GPT with an MoEFeedForward in every block."""

    def __init__(self, cfg, noise=0.0, router_std=None, **moe):
        super().__init__(cfg)
        for block in self.blocks:
            block.feed_forward = MoEFeedForward(cfg, **moe)
            block.feed_forward.apply(init_weights)
            if router_std is not None:  # a larger router at the start: staged collapse
                torch.nn.init.normal_(block.feed_forward.router.weight, std=router_std)
            if noise:
                block.feed_forward.router = Noisy(block.feed_forward.router, noise)

    def aux(self):
        return sum(block.feed_forward.aux for block in self.blocks)

    def load(self):
        """(layers, experts): each expert's share of the last batch's routed slots."""
        return torch.stack([block.feed_forward.load for block in self.blocks])


def make(spec):
    """A dense model for {"ff_mult": m}; otherwise an MoEGPT with spec's keywords."""
    if "ff_mult" in spec:
        return GPT(GPTConfig(**{**CFG.__dict__, "ff_mult": spec["ff_mult"]}))
    return MoEGPT(CFG, **spec)


def train(model, corpus, seed, steps=STEPS):
    """Chapter 15's recipe with the routers' loss added. Every EVERY steps: step, train
    cross-entropy, balancing loss, and each layer's expert shares on that batch."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=LR)
    record = {"steps": [], "ce": [], "aux": [], "load": [], "curve": []}
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = recipe_lr(_recipe(steps), step)
        x, y = batch(corpus.train, CFG.block_size, BATCH, g)
        ce = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        aux = model.aux() if isinstance(model, MoEGPT) else torch.zeros(())
        opt.zero_grad()
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % EVERY == 0 or step + 1 == steps:
            record["steps"].append(step)
            record["ce"].append(ce.item())
            record["aux"].append(aux.item())
            if isinstance(model, MoEGPT):
                record["load"].append(model.load().tolist())
        if (step + 1) % 500 == 0 or step + 1 == steps:
            record["curve"].append(evaluate(model, corpus.val, CFG.block_size)[0])
    return record


def _recipe(steps):
    from lab.base_model import TrainRecipe

    return TrainRecipe(steps=steps, batch_size=BATCH, lr=LR, warmup=WARMUP)


def name(spec):
    return "-".join(f"{k}{v}" for k, v in sorted(spec.items()))


def run(seed=1, steps=STEPS, **spec):
    """The record: spec, seed, parameters, val, seconds, curves. Weights in <stem>.pt."""
    spec = spec or MOE
    lab = ROOT / "code" / "lab"
    frozen = (lab / f for f in ("gpt.py", "base_model.py", "corpus.py", "schedules.py"))
    key = fingerprint(HERE / "moe.py", HERE / "moe_run.py",
                      inspect.getsource(modern.MoEFeedForward), *frozen)
    stem = f"lm18-{name(spec)}-s{steps}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "moe_run.py"), json.dumps(spec), str(seed),
               str(steps), stem]
    cache = cached_run(stem, command, outputs=(".json", ".pt"))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def trained(seed=1, steps=STEPS, **spec):
    """The trained model of run(seed, steps, **spec)."""
    from lab.runcache import cache_dir

    spec = spec or MOE
    run(seed, steps, **spec)
    stem = next(cache_dir().glob(f"lm18-{name(spec)}-s{steps}-seed{seed}-*.pt")).stem
    model = make(spec)
    model.load_state_dict(torch.load(cache_dir() / f"{stem}.pt"))
    return model.eval()
