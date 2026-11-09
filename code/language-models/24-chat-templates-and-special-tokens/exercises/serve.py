"""Serving the chat model: prompt it with a template, read its reply, score the replies."""
from collections import defaultdict

import torch
from dialogues import kind
from lab.chat import SPECIALS
from lab.sampling import generate
from template import render

END = SPECIALS["end"]


def reply(tok, ids):
    """The text the model wrote, up to its first <|end|>; and whether it wrote one."""
    stop = END in ids
    ids = ids[:ids.index(END)] if stop else ids
    return tok.decode([i for i in ids if i < 512]), stop


def answers(model, tok, dialogues, n=6, raw=False, **switches):
    """Greedy replies to the last request of each dialogue, prompts of one length batched
    together: (text, stopped) for each, or the n ids written if raw."""
    prompts = [render(tok, d[:-1], open_reply=True, **switches) for d in dialogues]
    by_length = defaultdict(list)
    for i, p in enumerate(prompts):
        by_length[len(p)].append(i)
    out = [None] * len(prompts)
    for length, rows in by_length.items():
        ids = torch.tensor([prompts[i] for i in rows])
        with torch.no_grad():
            written = generate(model, ids, n, temperature=0, stop=(END,))[:, length:]
        for i, w in zip(rows, written.tolist(), strict=True):
            out[i] = w if raw else reply(tok, w)
    return out


def accuracy(model, tok, dialogues, **switches):
    """The share of replies equal to the answer, overall and by kind, and the share that
    stopped."""
    got = answers(model, tok, dialogues, **switches)
    right = [text.strip() == d[-1]["content"]
             for (text, _), d in zip(got, dialogues, strict=True)]
    out = {"all": sum(right) / len(right), "stopped": sum(s for _, s in got) / len(got)}
    for k in ("repeat", "add"):
        mine = [r for r, d in zip(right, dialogues, strict=True) if kind(d) == k]
        out[k] = sum(mine) / len(mine)
    return out
