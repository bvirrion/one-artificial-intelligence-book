"""Numbers the solutions of chapter 23 quote: python answers.py prints them all. Seconds to a
minute each, once the runs are cached, except exercise 8's run (about 6 laptop minutes, once).
"""
import json
import math
import re
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness import _key, nar_model  # noqa: E402
from nar import MASK, PROMPT, N, mask_predict, repeats, score, still_masked  # noqa: E402


def _output(step):
    return (HERE.parent / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def _setup():
    scorer = base_model("base")[0].eval()
    prompts, _ = batch(load_corpus().val, PROMPT, 64, torch.Generator().manual_seed(3))
    return scorer, prompts


def _g():
    return torch.Generator().manual_seed(5)


def cost():
    """Exercise 1: positions read by 32 passes of the base model with no cache, against one
    pass over the 48-token window; and s01's measured ratio."""
    read = sum(range(PROMPT, PROMPT + N))
    m = re.search(r"writing them (\d+) ms, reading 48 tokens once ([\d.]+) ms", _output("s01_cost"))
    return {"positions": read, "ratio": read / (PROMPT + N),
            "measured": int(m.group(1)) / float(m.group(2)),
            "per_pass_ms": int(m.group(1)) / N, "window_ms": float(m.group(2))}


def schedules(passes=10, n=N):
    """Exercise 2: masks left after each pass, and tokens written in it, linear and cosine."""
    out = {}
    for s in ("linear", "cosine"):
        left = [still_masked(k, passes, s, n) for k in range(1, passes + 1)]
        written = [b - a for a, b in zip(left, [n, *left[:-1]], strict=True)]
        out[s] = {"left": left, "written": written}
    out["mask_predict"] = [int(n * (passes - t) / passes) for t in range(1, passes + 1)]
    return out


def loop(period=3, n=N):
    """Exercise 3: the two measures of a sequence that repeats a loop of distinct tokens."""
    seq = torch.tensor([[i % period for i in range(n)]])
    return repeats(seq)


@torch.no_grad()
def length():
    """Exercise 4: 16 tokens written in 8 passes in a window of 32, against the first 16 of
    the usual 32 written in 8 passes."""
    scorer, prompts = _setup()
    model = nar_model()
    short = mask_predict(model, prompts, 8, temperature=1.0, g=_g(), n=16)
    full = mask_predict(model, prompts, 8, temperature=1.0, g=_g())
    return {"n16": [score(scorer, prompts, short).mean().item(), repeats(short)[1]],
            "first16": [score(scorer, prompts, full[:, :16]).mean().item(),
                        repeats(full[:, :16])[1]],
            "n32": [score(scorer, prompts, full).mean().item(), repeats(full)[1]]}


@torch.no_grad()
def temperatures():
    """Exercise 5: base model's loss and distinct bigrams at three temperatures, 8 and 32
    passes."""
    scorer, prompts = _setup()
    model = nar_model()
    out = {}
    for t in (0.0, 0.7, 1.0):
        for passes in (8, 32):
            cont = mask_predict(model, prompts, passes, temperature=t, g=_g())
            out[(t, passes)] = [score(scorer, prompts, cont).mean().item(), repeats(cont)[1]]
    return out


def modes(p=0.6):
    """Exercise 6: two places, New York with probability p, Los Angeles otherwise. Writing
    both in one pass samples each word from its own marginal; a mismatch is a city that does
    not exist."""
    one_pass = p * (1 - p) + (1 - p) * p
    return {"one_pass_sampled": one_pass, "argmax_right": max(p, 1 - p), "two_passes": 0.0}


@torch.no_grad()
def by_order(model, prompts, order, temperature=1.0, g=None, n=N):
    """32 passes writing one token each, in a fixed order of positions (B, n)."""
    B = prompts.shape[0]
    ids = torch.cat([prompts, torch.full((B, n), MASK)], 1)
    rows = torch.arange(B)
    for k in range(n):
        pos = order[:, k]
        probs = model(ids)[rows, PROMPT + pos].softmax(-1)
        probs[:, MASK] = 0
        pick = torch.multinomial(probs ** (1 / temperature), 1, generator=g)[:, 0]
        ids[rows, PROMPT + pos] = pick
    return ids[:, -n:]


def order():
    """Exercise 7: 32 passes, one token each, left to right and in a random order, against
    mask-predict's confidence order."""
    scorer, prompts = _setup()
    model = nar_model()
    B = len(prompts)
    shuffled = torch.stack([torch.randperm(N, generator=torch.Generator().manual_seed(9 + i))
                            for i in range(B)])
    out = {}
    for name, o in (("left_to_right", torch.arange(N).expand(B, N)), ("random", shuffled)):
        cont = by_order(model, prompts, o, g=_g())
        out[name] = [score(scorer, prompts, cont).mean().item(), repeats(cont)[1]]
    cont = mask_predict(model, prompts, 32, temperature=1.0, g=_g())
    out["confidence"] = [score(scorer, prompts, cont).mean().item(), repeats(cont)[1]]
    return out


def distill() -> dict:
    """Exercise 8: the cached run of distill_run.py."""
    stem = f"lm23-distill-{fingerprint(HERE / 'distill_run.py')}-{_key()}"
    out = cached_run(stem, [sys.executable, str(HERE / "distill_run.py"), stem], (".json",))
    return json.loads((out / stem).with_suffix(".json").read_text(encoding="utf8"))


@torch.no_grad()
def passes64():
    """The weekend problem: 64 passes, sampled, scored as s08 scores."""
    scorer, prompts = _setup()
    cont = mask_predict(nar_model(), prompts, 64, temperature=1.0, g=_g())
    return [score(scorer, prompts, cont).mean().item(), repeats(cont)[1]]


def fit(points=((8, 4.742), (16, 4.152), (32, 3.669)), target=2.462):
    """The weekend problem: least squares of loss on log2(passes), and the passes at which
    the line reaches the target."""
    xs = [math.log2(p) for p, _ in points]
    ys = [y for _, y in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    b /= sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    return {"a": a, "b": b, "passes": 2 ** ((target - a) / b)}


if __name__ == "__main__":
    for name in ("cost", "schedules", "loop", "modes", "fit", "length", "temperatures",
                 "order", "passes64", "distill"):
        print(name, globals()[name]())
