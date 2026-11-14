"""Ch. 3's prompts: task prompts in the chat template, their answer tokens, and pairs of
prompts of one length whose answers differ, both answered right by ASSISTANT (Book 9 ch. 5,
the BASE tier)."""

import random

import torch
from lab.sft import chat_prompt
from lab.tasks import Task, plural, word_lists

POSITION_NAMES = [
    "begin",
    "user",
    "F",
    "ir",
    "st",
    " le",
    "t",
    "ter",
    " of",
    "word 1",
    "word 2",
    "word 3",
    "end",
    "assistant",
]


def task(word, family="first_letter"):
    if family == "first_letter":
        return Task(family, f"First letter of {word}", word[0])
    return Task(family, f"Plural of {word}", plural(word))


def prompt(tok, word, family="first_letter"):
    return chat_prompt(tok, task(word, family))


def answer(tok, word, family="first_letter"):
    """The first token of the right reply."""
    return tok.encode(task(word, family).answer)[0]


@torch.no_grad()
def right_words(model, tok, length=None, family="first_letter", limit=1500):
    """Seen words whose prompt has `length` tokens (default: 14, or for plurals the commonest
    length) and whose first reply token is right under greedy decoding."""
    if length is None:
        sizes = [len(prompt(tok, w, family)) for w in word_lists()[0][:limit]]
        length = 14 if family == "first_letter" else max(set(sizes), key=sizes.count)
    words = [w for w in word_lists()[0][:limit] if len(prompt(tok, w, family)) == length]
    ids = torch.tensor([prompt(tok, w, family) for w in words])
    top = model(ids)[:, -1].argmax(-1).tolist()
    return [w for w, t in zip(words, top, strict=True) if t == answer(tok, w, family)]


def word_pairs(model, tok, n=200, seed=1, family="first_letter"):
    """n (clean, corrupt) word pairs: prompts of one length, different first reply tokens."""
    words = right_words(model, tok, family=family)
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.sample(words, 2)
        if answer(tok, a, family) != answer(tok, b, family):
            out.append((a, b))
    return out


def batch(tok, pairs, family="first_letter"):
    """Token tensors (n, T) of the clean and corrupt prompts, and the answer tokens."""
    clean = torch.tensor([prompt(tok, a, family) for a, _ in pairs])
    corrupt = torch.tensor([prompt(tok, b, family) for _, b in pairs])
    right = torch.tensor([answer(tok, a, family) for a, _ in pairs])
    wrong = torch.tensor([answer(tok, b, family) for _, b in pairs])
    return clean, corrupt, right, wrong


def logit_diff(logits, right, wrong):
    """Per row: the right answer's logit minus the wrong one's, at the last position."""
    last = logits[:, -1]
    return last.gather(1, right[:, None])[:, 0] - last.gather(1, wrong[:, None])[:, 0]


@torch.no_grad()
def restoration(
    model,
    clean,
    corrupt,
    right,
    wrong,
    sites,
    positions=range(9, 14),
    noising=False,
    values=None,
):
    """(sites, positions, pairs): the share of the clean-minus-corrupted logit difference
    restored, per pair, when one site at one position takes the clean run's value in the
    corrupted run (noising: the reverse, and the result is 1 - the share lost).
    values: replacement activations {site: tensor} to use instead of the source run's own."""
    from lab.interp import run_with_cache, run_with_patch

    high, low = (
        logit_diff(model(clean), right, wrong),
        logit_diff(model(corrupt), right, wrong),
    )
    source, target = (corrupt, clean) if noising else (clean, corrupt)
    cache = values if values is not None else run_with_cache(model, source, sites)[1]
    out = torch.zeros(len(sites), len(positions), len(clean))
    for i, site in enumerate(sites):
        for j, p in enumerate(positions):
            logits = run_with_patch(model, target, {site: ([p], cache[site][:, [p]])})
            out[i, j] = (logit_diff(logits, right, wrong) - low) / (high - low)
    return out


def bootstrap(x, n=1000, seed=0):
    """A 95 % percentile interval of the mean of x over its last axis, resampling pairs."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, x.shape[-1], (n, x.shape[-1]), generator=g)
    means = x[..., idx].mean(-1)  # (..., n)
    return means.quantile(0.025, dim=-1), means.quantile(0.975, dim=-1)
