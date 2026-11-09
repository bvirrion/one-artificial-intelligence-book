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


def sampler(temperature, seed=2):
    """A pick that draws from softmax(logits / temperature), with its own generator."""
    g = torch.Generator().manual_seed(seed)

    def pick(logits):
        return torch.multinomial((logits / temperature).softmax(dim=-1), 1, generator=g)

    return pick


@torch.no_grad()
def entropy_at(model, data, temperature, windows=64):
    """Mean entropy, in nats, of the next-token distribution at every position of windows cut side by side."""
    size = model.cfg.block_size
    x = torch.stack([data[i * size:(i + 1) * size] for i in range(windows)])
    logp = (model(x) / temperature).log_softmax(dim=-1)
    return -(logp.exp() * logp).sum(dim=-1).mean().item()


model, tok = base_model("small")
prompts, starts = paragraph_prompts(tok, load_corpus("base").val)
with torch.no_grad():
    scaled = model(prompts[13:14])[:, -1] / 0
print(f"logits / 0: {scaled.isinf().sum().item()} infinite, {scaled.isnan().sum().item()} nan")
print(f"softmax: {scaled.softmax(dim=-1).isnan().sum().item()} nan of {scaled.shape[-1]}")
extend(model, prompts, 50, sampler(0))
