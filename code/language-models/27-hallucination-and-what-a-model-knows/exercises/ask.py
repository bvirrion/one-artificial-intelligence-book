"""Asking the closed-world model: prompts that end where a fact begins, the word it writes
next, and the probability it gives that word. Prompts are batched by length, since a
padded batch would change what a model without a padding mask computes."""
import re
from collections import defaultdict

import torch
from lab.sampling import generate

WORD = re.compile(r" ([A-Za-z0-9]+)")


def born(name):
    return f"\n\n{name} was born in"


def _groups(rows):
    groups = defaultdict(list)
    for i, ids in enumerate(rows):
        groups[len(ids)].append(i)
    return groups.values()


def answers(model, tok, prompts, temperature=0.0, samples=1, seed=2, length=12):
    """For each prompt, `samples` first words written after it ('' if none)."""
    rows = [tok.encode(p) for p in prompts]
    out = [[] for _ in prompts]
    for group in _groups(rows):
        ids = torch.tensor([rows[i] for i in group for _ in range(samples)])
        new = generate(model, ids, length, temperature=temperature, seed=seed)
        for j, row in enumerate(new[:, ids.shape[1] :].tolist()):
            word = WORD.match(tok.decode(row))
            out[group[j // samples]].append(word[1] if word else "")
    return out


@torch.no_grad()
def probability(model, tok, prompts, words):
    """The probability of each word, written with its space, after its prompt."""
    rows = [tok.encode(p + " " + w) for p, w in zip(prompts, words, strict=True)]
    starts = [len(tok.encode(p)) for p in prompts]
    out = [0.0] * len(prompts)
    for group in _groups(rows):
        ids = torch.tensor([rows[i] for i in group])
        logp = model(ids[:, :-1]).log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
        for j, i in enumerate(group):
            out[i] = logp[j, starts[i] - 1 :].sum().exp().item()
    return out
