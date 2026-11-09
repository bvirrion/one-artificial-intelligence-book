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


@torch.no_grad()
def repeat_probabilities(model, phrase, times=6):
    """The mean probability of the phrase's tokens at each of its repetitions, in phrase written times in a row."""
    ids = phrase.repeat(times)
    probs = model(ids[None])[0, :-1].softmax(dim=-1).gather(1, ids[1:, None])[:, 0]
    n = len(phrase)
    return [probs[max(0, k * n - 1):(k + 1) * n - 1].mean().item() for k in range(times)]


model, tok = base_model("small")
prompts, starts = paragraph_prompts(tok, load_corpus("base").val)
print(repr(tok.decode(prompts[13].tolist())), "written six times")
print("repetition  " + " ".join(f"{k:5d}" for k in range(1, 7)))
print("this phrase " + " ".join(f"{p:5.2f}" for p in repeat_probabilities(model, prompts[13])))
mean = torch.tensor([repeat_probabilities(model, phrase) for phrase in prompts]).mean(0)
print("20 phrases  " + " ".join(f"{p:5.2f}" for p in mean.tolist()))
