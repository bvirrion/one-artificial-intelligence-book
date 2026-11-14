"""Ch. 4's purpose-built model, COPIER: lab.gpt's GPT with its feed-forward layers taken out,
trained on windows of the base corpus in which a passage is repeated. Chapter-local, not lab.

    attention_only(layers=2, seed=0) -> GPT       untrained
    repeats(data, n, generator, share=1.0) -> (x, y, spans)   spans[i] = (a, b, length)
    copy_losses(model, x, y, spans) -> (first, second)        mean loss on each copy
    copier(layers=2, steps=4000, share=1.0) -> (GPT, history), trained once and cached
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

T = 64  # tokens per window


class NoFeedForward(nn.Module):
    """Stands in for a block's feed-forward layer and adds nothing to the stream."""

    def forward(self, x):
        return torch.zeros_like(x)


def attention_only(layers=2, seed=0):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=528, d=64, heads=2, layers=layers, block_size=T))
    for block in model.blocks:
        block.feed_forward = NoFeedForward()  # hooks on "mlp.l" now read zeros
    return model


def repeats(data, n, generator, share=1.0, lo=16, hi=30):
    """n windows of T tokens (and targets); in a share of them a passage of lo to hi tokens
    is copied from position a to a later position b, inside the same window."""
    starts = torch.randint(len(data) - T - 1, (n,), generator=generator)
    x = torch.stack([data[s : s + T + 1] for s in starts.tolist()])
    spans = []
    for i in range(n):
        if torch.rand(1, generator=generator).item() >= share:
            spans.append(None)
            continue
        length = int(torch.randint(lo, hi + 1, (1,), generator=generator))
        a = int(torch.randint(0, T + 1 - 2 * length, (1,), generator=generator))
        b = int(torch.randint(a + length, T + 2 - length, (1,), generator=generator))
        x[i, b : b + length] = x[i, a : a + length]
        spans.append((a, b, length))
    return x[:, :-1], x[:, 1:], spans


@torch.no_grad()
def copy_losses(model, x, y, spans):
    """Mean loss of predicting tokens 2 to length of the first copy, and of the second."""
    loss = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
    keep = [(i, s) for i, s in enumerate(spans) if s is not None]
    first = torch.cat([loss[i, a : a + n - 1] for i, (a, b, n) in keep])
    second = torch.cat([loss[i, b : b + n - 1] for i, (a, b, n) in keep])
    return first.mean().item(), second.mean().item()


def _settings(layers, steps, share, seed):
    return {"layers": layers, "steps": steps, "share": share, "seed": seed}


def _stem(settings):
    key = fingerprint(Path(__file__), sorted(settings.items()), torch.__version__)
    return f"aln-copier-{settings['layers']}-{key}"


def _train(settings):
    """The subprocess: train, log both copies' losses every 100 steps, save."""
    torch.set_num_threads(1)
    corpus = load_corpus("base")
    model = attention_only(settings["layers"], settings["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(settings["seed"] + 1)
    val = repeats(corpus.val, 128, torch.Generator().manual_seed(99))
    history, begin = [], time.perf_counter()
    for step in range(settings["steps"] + 1):
        if step % 100 == 0:
            model.eval()
            history.append([step, *copy_losses(model, *val)])
            model.train()
        if step == settings["steps"]:
            break
        x, y, _ = repeats(corpus.train, 32, g, settings["share"])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    stem = _stem(settings)
    report = {**settings, "history": history, "seconds": time.perf_counter() - begin}
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json(report, cache_dir() / f"{stem}.json")


def copier(layers=2, steps=4000, share=1.0, seed=0):
    """(GPT in eval mode, history [[step, first-copy loss, second-copy loss], ...])."""
    settings = _settings(layers, steps, share, seed)
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = attention_only(layers, seed)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return model.eval(), report["history"]


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
