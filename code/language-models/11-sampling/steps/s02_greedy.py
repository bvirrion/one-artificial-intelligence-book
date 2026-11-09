import textwrap

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus


def show(text, width=88):
    """Print text wrapped to width, with a bar where it breaks a line."""
    print(textwrap.fill(text.replace("\n", " | "), width))


def paragraph_prompts(tok, data, n=20, length=8):
    """The first length tokens of n distinct paragraphs of data, spread evenly, and where they start."""
    breaks = torch.tensor([tok.decode([i]).endswith("\n") for i in range(tok.vocab_size)])
    found = {}
    for start in (breaks[data[:-200]].nonzero().flatten() + 1).tolist():
        found.setdefault(tuple(data[start:start + length].tolist()), start)
    starts = sorted(found.values())
    starts = [starts[i] for i in torch.linspace(0, len(starts) - 1, n).long().tolist()]
    return torch.stack([data[s:s + length] for s in starts]), starts


@torch.no_grad()
def extend(model, ids, n, pick):
    """Append n tokens to ids (B, T), each chosen by pick from the logits (B, n_v) of the last position."""
    for _ in range(n):
        logits = model(ids[:, -model.cfg.block_size:])[:, -1]
        ids = torch.cat([ids, pick(logits)], dim=1)
    return ids


def greedy(logits):
    return logits.argmax(dim=-1, keepdim=True)


def loop_of(seq):
    """(onset, period) of the shortest cycle repeated three times or more over the last 12 tokens or more."""
    for onset in range(len(seq) - 11):
        tail = seq[onset:]
        for period in range(1, len(tail) // 3 + 1):
            if tail[period:] == tail[:-period]:
                return onset, period
    return None


model, tok = base_model("small")
prompts, starts = paragraph_prompts(tok, load_corpus("base").val)
out = extend(model, prompts, 100, greedy)
for row in (0, 13):
    show(tok.decode(out[row].tolist()))
loops = [loop_of(row[8:].tolist()) for row in out]
print(f"{sum(lp is not None for lp in loops)} of {len(loops)} greedy continuations end in a loop")
print("onsets ", sorted(lp[0] for lp in loops if lp))
print("periods", sorted(lp[1] for lp in loops if lp))
