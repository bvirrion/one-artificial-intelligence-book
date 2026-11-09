import textwrap

import torch
from lab.base_model import base_model
from lab.baseline import backoff_val_loss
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


def penalise(logits, ids, penalty):
    """Make the tokens in ids less likely: divide a positive logit by penalty, multiply a negative one."""
    return logits.scatter(1, ids, logits.gather(1, ids) / penalty)


@torch.no_grad()
def extend(model, ids, n, pick, penalty=1.0):
    """Append n tokens to ids (B, T), each chosen by pick from the logits (B, n_v) of the last position."""
    for _ in range(n):
        logits = model(ids[:, -model.cfg.block_size:])[:, -1]
        if penalty != 1.0:
            logits = penalise(logits, ids, penalty)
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


def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    """Divide by temperature, then keep the top_k tokens, then the smallest set whose mass reaches top_p."""
    logits = logits / temperature
    if top_k is not None:
        floor = logits.topk(top_k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < floor, float("-inf"))
    if top_p is not None:
        probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
        before = probs.cumsum(dim=-1) - probs
        drop = torch.zeros_like(logits, dtype=torch.bool).scatter(1, order, before >= top_p)
        logits = logits.masked_fill(drop, float("-inf"))
    return logits


def sampler(temperature=1.0, top_k=None, top_p=None, seed=2):
    """A pick that draws from the filtered logits; temperature 0 is greedy."""
    g = torch.Generator().manual_seed(seed)

    def pick(logits):
        if temperature == 0:
            return greedy(logits)
        probs = filter_logits(logits, temperature, top_k, top_p).softmax(dim=-1)
        return torch.multinomial(probs, 1, generator=g)

    return pick


@torch.no_grad()
def entropy_at(model, data, temperature, windows=64):
    """Mean entropy, in nats, of the next-token distribution at every position of windows cut side by side."""
    size = model.cfg.block_size
    x = torch.stack([data[i * size:(i + 1) * size] for i in range(windows)])
    logp = (model(x) / temperature).log_softmax(dim=-1)
    return -(logp.exp() * logp).sum(dim=-1).mean().item()


@torch.no_grad()
def nucleus_sizes(model, data, top_p, windows=64):
    """How many tokens top_p keeps at every position of windows cut side by side."""
    size = model.cfg.block_size
    x = torch.stack([data[i * size:(i + 1) * size] for i in range(windows)])
    kept = filter_logits(model(x).flatten(0, 1), top_p=top_p).isfinite()
    return kept.sum(dim=-1).float()


def repeat_rate(seq, n=4):
    """The share of the n-grams of seq that already occurred earlier in it."""
    grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return sum(g in set(grams[:i]) for i, g in enumerate(grams)) / len(grams)


@torch.no_grad()
def mean_logprob(model, ids, start):
    """Mean log-probability, at temperature 1, of the tokens of ids from start on, each given the block before it."""
    size, total = model.cfg.block_size, 0.0
    for t in range(start, ids.shape[1]):
        logp = model(ids[:, max(0, t - size):t])[:, -1].log_softmax(dim=-1)
        total += logp.gather(1, ids[:, t:t + 1]).mean().item()
    return total / (ids.shape[1] - start)


def scores(model, corpus, ids, start=8):
    """Loops, repeat rate, distinct tokens, the model's log-probability and the back-off model's loss."""
    rows = ids[:, start:]
    loops = sum(loop_of(row.tolist()) is not None for row in rows)
    repeats = sum(repeat_rate(row.tolist()) for row in rows) / len(rows)
    distinct = len(set(rows.flatten().tolist())) / rows.numel()
    judge = backoff_val_loss(corpus.train, 6, 528, 100, val=rows.flatten())
    return loops, repeats, distinct, mean_logprob(model, ids, start), judge


class Lowered(torch.nn.Module):
    """model with every logit lowered by 10: the same probabilities, and the same samples without a penalty."""

    def __init__(self, model):
        super().__init__()
        self.model, self.cfg = model, model.cfg

    def forward(self, ids):
        return self.model(ids) - 10


print("logits [2, -1, -3], all seen, penalty 1.2:")
print(penalise(torch.tensor([[2.0, -1, -3]]), torch.tensor([[0, 1, 2]]), 1.2))
model, tok = base_model("small")
corpus = load_corpus("base")
prompts, starts = paragraph_prompts(tok, corpus.val)
print("setting                 loops  repeat  distinct  log-prob  back-off")
for name, net, temperature in [("greedy, 1.2", model, 0), ("temp. 0.7, 1.2", model, 0.7),
                               ("lowered, greedy, 1.2", Lowered(model), 0)]:
    ids = extend(net, prompts, 100, sampler(temperature), 1.2)
    loops, repeats, distinct, logprob, judge = scores(model, corpus, ids)
    print(f"{name:22s} {loops:5d} {repeats:7.3f} {distinct:9.3f} {logprob:9.2f} {judge:9.2f}")
show(tok.decode(extend(Lowered(model), prompts[13:14], 50, sampler(0), 1.2)[0].tolist()))
