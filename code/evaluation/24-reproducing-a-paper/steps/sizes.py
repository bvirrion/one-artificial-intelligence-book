"""Ch. 24's model family: five widths of lab.reasoning's addition model, three seeds each,
trained once on four-digit sums and cached; their replies on held-out sums, greedy or
sampled; and every metric of the chapter, item by item."""
import functools
import json
import sys
from pathlib import Path

import torch
from grading import answer, digits_right, edit, tokens
from lab import reasoning as R
from lab.pocket import pocket_model
from lab.runcache import cached_run, fingerprint

WIDTHS = (16, 24, 32, 48, 64)
SEEDS = (1, 2, 3)
SPEC = {"digits": 4, "updates": 3000, "lr": 1e-3}
TRAIN = Path(__file__).with_name("train_size.py")


@functools.cache
def model(d: int, seed: int):
    """The trained model of width d and this seed, in eval mode."""
    spec = {**SPEC, "d": d, "seed": seed}
    stem = "ev24-" + fingerprint(TRAIN, R._code(), sorted(spec.items()), torch.__version__)
    path = cached_run(stem, [sys.executable, str(TRAIN), json.dumps({**spec, "stem": stem})],
                      outputs=(".pt",))
    net = pocket_model(R.TOK, d=d, T=32, seed=seed)
    net.load_state_dict(torch.load(path / f"{stem}.pt", weights_only=True))
    return net.eval()


@functools.cache
def tasks(n: int = 400) -> tuple:
    """n held-out four-digit sums; the first 400 are the same for every n."""
    return tuple(R.add_tasks(n, 4, seed=7, split="test"))


@functools.cache
def replies(d: int, seed: int, decoding: str = "greedy", n: int = 400) -> tuple:
    """The model's reply to each held-out sum: greedy, or one sample at temperature 1."""
    prompts = [t.prompt for t in tasks(n)]
    if decoding == "greedy":
        return tuple(R.answer_all(model(d, seed), prompts, max_new=8))
    return tuple(R.sample_texts(model(d, seed), prompts, k=1, temperature=1.0, seed=0))


def scores(metric: str, d: int, seed: int, decoding: str = "greedy", unit: int = 1,
           n: int = 400) -> list[float]:
    """One number per sum, higher is better: exact match, digits right, or minus the edit
    distance in tokens of `unit` digits."""
    out = []
    for task, reply in zip(tasks(n), replies(d, seed, decoding, n), strict=True):
        if metric == "exact":
            out.append(float(R.grade_add(task, reply)))
        elif metric == "digits":
            out.append(digits_right(reply, task.answer))
        else:
            out.append(-edit(tokens(answer(reply), unit), tokens(task.answer, unit)))
    return out


def columns(metric: str, seeds=SEEDS, **kw) -> list[list[float]]:
    """Per width, each sum's score averaged over the seeds: the family's item-level data."""
    per = [[scores(metric, d, s, **kw) for s in seeds] for d in WIDTHS]
    return [[sum(v) / len(v) for v in zip(*runs, strict=True)] for runs in per]


def curve(cols: list[list[float]]) -> list[float]:
    """The family's mean score at each width."""
    return [sum(c) / len(c) for c in cols]
