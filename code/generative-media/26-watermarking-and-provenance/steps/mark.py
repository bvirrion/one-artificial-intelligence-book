"""Chapter 26's text watermark on the base model: a key splits the vocabulary in two after each
token, the marked sampler adds delta to the green half's logits, and the detector counts green
tokens. Prompts are 16-token windows of the corpus's validation text."""
import math

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.stepruns import trained

GAMMA, DELTA, KEY, THRESHOLD = 0.5, 2.0, 26, 4.76  # P(z > 4.76) < 1e-6 by chance


def train(name, n, delta, temperature=1.0):
    """n tokens after each of the 100 prompts, marked with delta (0 for plain text)."""
    table = green_table() if delta else None
    text, entropy = sample(model(), prompts(), n, table, delta, temperature)
    return {"text": text, "entropy": entropy}


def green_table(key=KEY, vocab=528, gamma=GAMMA):
    """(vocab, vocab) booleans: row p is the green list after token p, drawn from key and p."""
    table = torch.zeros(vocab, vocab, dtype=torch.bool)
    for p in range(vocab):
        g = torch.Generator().manual_seed(key * 100_003 + p)
        table[p, torch.randperm(vocab, generator=g)[: int(gamma * vocab)]] = True
    return table


def prompts(n=100, length=16, seed=26):
    data = load_corpus().val
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(data) - length, (n,), generator=g)
    return torch.stack([data[s : s + length] for s in starts])


@torch.no_grad()
def sample(model, start, n, table=None, delta=DELTA, temperature=1.0, seed=0):
    """n tokens after each row of start (B, T), delta added to the green logits when a table is
    given; also the entropy of each unmarked next-token distribution, in nats."""
    g = torch.Generator().manual_seed(seed)
    ids, entropy = start, []
    for _ in range(n):
        logits = model(ids[:, -model.cfg.block_size :])[:, -1] / temperature
        entropy.append(-(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1))
        if table is not None:
            logits = logits + delta * table[ids[:, -1]]
        ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1, generator=g)], 1)
    return ids[:, start.shape[1] :], torch.stack(entropy, 1)


def model():
    return base_model("base")[0].eval()


# The training runs
RUNS = {"plain": (400, 0.0), "marked": (400, DELTA), "delta-1": (112, 1.0),
        "delta-4": (112, 4.0), "cold": (200, DELTA, 0.5)}


def texts(name):
    """(texts, entropies) of a run of RUNS, generated once and cached."""
    run = trained(__file__, name, *RUNS[name])
    return run["text"], run["entropy"]


def z_score(text, table, gamma=GAMMA):
    """(B,) z-scores: the green tokens among text[:, 1:], against a share gamma by chance."""
    hits = table[text[:, :-1], text[:, 1:]].float().sum(1)
    t = text.shape[1] - 1
    return (hits - gamma * t) / math.sqrt(t * gamma * (1 - gamma))


@torch.no_grad()
def next_logits(model, ids, chunk=64):
    """(B, L, V): the logits after each position, each with 64 to 128 tokens of context."""
    out, done = [], 0
    while done < ids.shape[1]:
        end = min(done + chunk, ids.shape[1])
        out.append(model(ids[:, max(0, end - model.cfg.block_size) : end])[:, done - end :])
        done = end
    return torch.cat(out, 1)


def nll(model, start, text):
    """Mean negative log-likelihood, in nats a token, of text after start under model."""
    ids = torch.cat([start, text], 1)
    logp = next_logits(model, ids)[:, start.shape[1] - 1 : -1].log_softmax(-1)
    return float(-logp.gather(2, text[..., None]).mean())


def substitute(model, start, text, share, seed=0):
    """Each token of text replaced, with probability share, by a draw from the unmarked model
    given the original text before it: a seeded substitution attack."""
    g = torch.Generator().manual_seed(seed)
    logits = next_logits(model, torch.cat([start, text], 1))[:, start.shape[1] - 1 : -1]
    probs = logits.softmax(-1)
    draws = torch.multinomial(probs.flatten(0, 1), 1, generator=g).view(text.shape)
    return torch.where(torch.rand(text.shape, generator=g) < share, draws, text)
