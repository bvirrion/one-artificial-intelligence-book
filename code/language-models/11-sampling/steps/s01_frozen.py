import textwrap

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.trainer import sample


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


model, tok = base_model("small")
count = sum(p.numel() for p in model.parameters())
print(f"d={model.cfg.d} h={model.cfg.heads} N={model.cfg.layers} T={model.cfg.block_size}  {count:,} parameters")
prompts, starts = paragraph_prompts(tok, load_corpus("base").val)
print(f"{len(prompts)} prompts of {prompts.shape[1]} tokens from paragraphs of validation, such as")
for row in prompts[[0, 4, 13]]:
    print(" ", repr(tok.decode(row.tolist())))
show(sample(model, tok, tok.decode(prompts[13].tolist()), n=60, block_size=model.cfg.block_size))
