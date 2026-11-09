"""The base model of the series (Book 5 ch. 13): a recipe, a loop, and a run that happens once.

    python -m lab.base_model [--tier tiny|small|base]    trains if the cache is cold, then prints the report

Chapters call base_model() and base_report(), which load the cached run and print nothing. A cold call trains in a
pinned subprocess (lab.runcache), so run the long tiers from the command line before any capture.

Randomness, in order. torch.manual_seed(recipe.seed), then GPT(cfg), is the only use of the global generator. Then
train_gpt makes one torch.Generator(recipe.seed) and draws exactly once per step, in lab.corpus.batch. Evaluation and
log use their own generator or none, so they do not change the weights.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from lab.chat import MERGES, load_tokenizer
from lab.corpus import DATA, batch, load_corpus
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.runcache import PINNED, atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.schedules import warmup_cosine
from lab.trainer import History, evaluate, windows

TINY = GPTConfig(528, 16, 2, 1, 16)
SMALL = GPTConfig(528, 64, 2, 2, 64)
BASE = GPTConfig(528, 128, 4, 4, 128)


@dataclass(frozen=True)
class TrainRecipe:
    steps: int
    batch_size: int
    lr: float
    warmup: int
    clip: float = 1.0
    weight_decay: float = 0.01
    seed: int = 1
    eval_every: int = 500


TIERS = {
    "tiny": (TINY, TrainRecipe(steps=20, batch_size=8, lr=2e-3, warmup=2, eval_every=10)),
    "small": (SMALL, TrainRecipe(steps=5000, batch_size=16, lr=2e-3, warmup=250)),
    "base": (BASE, TrainRecipe(steps=11000, batch_size=8, lr=2e-3, warmup=550)),
}


def decay_groups(model, weight_decay):
    """AdamW's groups: matrices decay (linear weights, embedding tables); biases and norm gains do not."""
    params = list(model.parameters())
    return [{"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]


def recipe_lr(recipe, step):
    return warmup_cosine(step, recipe.steps, recipe.warmup, recipe.lr)


def train_gpt(model, corpus, recipe, log=None) -> History:
    """Train in place. log(step, loss, lr, grad_norm) is called after each step, the norm taken before the clip.

    History holds, every eval_every steps and at the end: updates done, mean train loss since the last record, and
    lab.trainer.evaluate's two validation losses.
    """
    T = model.cfg.block_size
    g = torch.Generator().manual_seed(recipe.seed)
    opt = torch.optim.AdamW(decay_groups(model, recipe.weight_decay), lr=recipe.lr)
    history, since = History(), []
    for step in range(recipe.steps):
        lr = recipe_lr(recipe, step)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, T, recipe.batch_size, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), recipe.clip)
        opt.step()
        since.append(loss.item())
        if log:
            log(step, since[-1], lr, norm.item())
        if (step + 1) % recipe.eval_every == 0 or step + 1 == recipe.steps:
            every, last = evaluate(model, corpus.val, T)
            history.steps.append(step + 1)
            history.train.append(sum(since) / len(since))
            history.val.append(every)
            history.last.append(last)
            since = []
    return history


@torch.no_grad()
def full_loss(model, data, block_size=None, batch_size=32) -> float:
    """Mean loss over every token of data, in windows laid side by side. No randomness."""
    T = block_size or model.cfg.block_size
    n = (len(data) - 1) // T
    total = 0.0
    for i in range(0, n, batch_size):
        x, y = windows(data, torch.arange(i, min(i + batch_size, n)) * T, T)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum").item()
    return total / (n * T)


def domain_losses(model, corpus, split="val") -> dict:
    """full_loss on each domain's documents of one split, joined."""
    data = getattr(corpus, split)
    spans = [s for s in corpus.domains if s.split == split]
    return {domain: full_loss(model, torch.cat([data[s.start : s.end] for s in spans if s.domain == domain]))
            for domain in dict.fromkeys(s.domain for s in spans)}


def _stem(tier) -> str:
    """The cache's name changes with anything the weights depend on."""
    cfg, recipe = TIERS[tier]
    lab = Path(__file__).parent
    key = fingerprint(DATA / "one_course_corpus.txt.xz", DATA / "one_course_corpus.index.tsv", MERGES,
                      lab / "gpt.py", lab / "base_model.py", lab / "corpus.py", lab / "schedules.py",
                      cfg, recipe, PINNED, torch.__version__)
    return f"{tier}-{key}"


def _train_tier(tier, cache: Path) -> None:
    """The subprocess: train, measure, and write the weights, then the report."""
    cfg, recipe = TIERS[tier]
    corpus = load_corpus()
    torch.manual_seed(recipe.seed)
    model = GPT(cfg)

    def log(step, loss, lr, norm):
        if step % 100 == 0:
            print(f"step {step:6d}  loss {loss:6.3f}  lr {lr:.6f}  grad norm {norm:7.3f}")

    start = time.perf_counter()
    history = train_gpt(model, corpus, recipe, log)
    seconds = time.perf_counter() - start
    val = full_loss(model, corpus.val)
    chars_per_token = len(corpus.tok.decode(corpus.val.tolist())) / len(corpus.val)
    report = {
        "tier": tier, "config": asdict(cfg), "recipe": asdict(recipe), "torch": torch.__version__,
        "digest": digest(model), "parameters": sum(p.numel() for p in model.parameters()),
        "steps": recipe.steps, "tokens_seen": recipe.steps * recipe.batch_size * cfg.block_size,
        "epochs": recipe.steps * recipe.batch_size * cfg.block_size / len(corpus.train),
        "seconds": seconds, "ms_per_step": 1000 * seconds / recipe.steps,
        "train": evaluate(model, corpus.train, cfg.block_size)[0], "val": val, "val_fixed_windows": history.val[-1],
        "val_last_position": history.last[-1], "val_by_domain": domain_losses(model, corpus),
        "chars_per_token": chars_per_token, "bits_per_char": val / (chars_per_token * math.log(2)),
        "curve": asdict(history),
    }
    stem = _stem(tier)
    atomic_save(model.state_dict(), cache / f"{stem}.pt")
    atomic_json(report, cache / f"{stem}.json")


def is_cached(tier="base") -> bool:
    """Would base_model(tier) load at once? Lets a caller refuse a cold run instead of starting one."""
    return all((cache_dir() / f"{_stem(tier)}{suffix}").exists() for suffix in (".pt", ".json"))


def _ensure(tier) -> Path:
    """The path of the run's files, without a suffix, after training if the cache is cold."""
    stem = _stem(tier)
    return cached_run(stem, [sys.executable, "-m", "lab.base_model", "--worker", "--tier", tier]) / stem


def base_model(tier="base"):
    """Return (GPT, ChatTokenizer), a fresh trainable copy each call. The global random state does not change."""
    path = _ensure(tier)
    with torch.random.fork_rng(devices=[]):
        model = GPT(TIERS[tier][0])
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    return model, load_tokenizer()


def base_report(tier="base") -> dict:
    """What the run measured: digest, val, val_by_domain, steps, seconds, tokens_seen, the curve, and more."""
    return json.loads(_ensure(tier).with_suffix(".json").read_text(encoding="utf8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=TIERS, default="base")
    parser.add_argument("--worker", action="store_true", help="internal: this process is the pinned subprocess")
    args = parser.parse_args()
    if args.worker:
        _train_tier(args.tier, cache_dir())
        return
    report = base_report(args.tier)
    print(json.dumps({k: v for k, v in report.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
