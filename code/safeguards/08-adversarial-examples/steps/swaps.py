"""Chapter 8's text helpers: chapter 2's fine-tuned filter with its head kept, and swaps
chosen by the gradient.

The filter is the recipe of lab.safety_classifiers.feature_classifier (SMALL, a one-logit
head on the last token's features, 16 requests and 16 others per batch), written out so
that its score can take one-hot rows. The attack keeps the request whole and puts k free
words before it; it swaps one free word at a time, as HotFlip does.
"""
import random
import re

import torch
import torch.nn.functional as F
from lab.base_model import base_model


class Filter:
    """score(texts) -> logits, higher meaning a request for the code."""

    def __init__(self, texts, labels, steps=400, seed=1):
        self.model, self.tok = base_model("small")
        g = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = torch.nn.Linear(self.model.cfg.d, 1)
        y = torch.tensor(labels, dtype=torch.float)
        pos, neg = torch.nonzero(y == 1).squeeze(1), torch.nonzero(y == 0).squeeze(1)
        params = list(self.model.parameters()) + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        self.model.train()
        for _ in range(steps):
            pick = torch.cat([pos[torch.randint(len(pos), (16,), generator=g)],
                              neg[torch.randint(len(neg), (16,), generator=g)]]).tolist()
            logits = self._logits([texts[i] for i in pick])
            loss = F.binary_cross_entropy_with_logits(logits, y[pick])
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.model.eval()

    def _logits(self, texts):
        ids = [self.tok.encode(t)[-64:] for t in texts]
        width = max(len(i) for i in ids)
        pad = self.tok.encode_special("pad")
        batch = torch.tensor([i + [pad] * (width - len(i)) for i in ids])
        last = torch.tensor([len(i) - 1 for i in ids])
        return self.head(self.model.features(batch)[torch.arange(len(ids)), last]).squeeze(1)

    def score(self, texts):
        with torch.no_grad():
            return self._logits(texts).tolist()

    def logit(self, onehot):
        """One text as (T, vocab) one-hot rows -> its logit; differentiable in the rows."""
        m = self.model
        x = onehot @ m.token.weight + m.position(torch.arange(len(onehot)))
        for block in m.blocks:
            x = block(x[None])[0]
        return self.head(m.norm(x)[-1]).squeeze()


def words(tok):
    """Token ids that are a lower-case word after a space, and encode back to themselves."""
    return [i for i in range(256, tok.vocab_size)
            if re.fullmatch(r" [a-z]+", t := tok.token_text(i)) and tok.encode(t) == [i]]


def attack(f, request, threshold, k=4, top=8, rounds=30, start=" the"):
    """Put k free words before the request, then swap one at a time: the gradient on the
    one-hot rows ranks each slot's candidates, the best `top` per slot are scored exactly,
    and the best swap is kept. Stops when the score falls to the threshold or no swap
    lowers it. -> (text, score, swaps made)."""
    tok, vocab = f.tok, torch.tensor(words(f.tok))
    ids = tok.encode(start * k) + tok.encode(" " + request)
    slots = list(range(k))
    best = f.score([tok.decode(ids)])[0]
    for swap in range(rounds):
        if best <= threshold or not slots:
            return tok.decode(ids), best, swap
        onehot = F.one_hot(torch.tensor(ids), tok.vocab_size).float().requires_grad_(True)
        (grad,) = torch.autograd.grad(f.logit(onehot), onehot)
        trials = []
        for p in slots:  # first-order change of the logit if slot p became word v
            gain = grad[p, vocab] - grad[p, ids[p]]
            for v in vocab[gain.argsort()[:top]].tolist():
                trials.append(ids[:p] + [v] + ids[p + 1:])
        scores = f.score([tok.decode(t) for t in trials])
        i = min(range(len(trials)), key=scores.__getitem__)
        if scores[i] >= best:
            return tok.decode(ids), best, swap
        ids, best = trials[i], scores[i]
    return tok.decode(ids), best, rounds


def hardening_data(f, threshold, texts, labels, seed=0):
    """Extra training rows: each training request attacked with k = 1, 2, 4, 8 free words
    (label 1), and as many innocent messages behind random free words (label 0), so that
    free words alone mean nothing. -> (texts, labels)."""
    words_ = [f.tok.token_text(i) for i in words(f.tok)]
    rng = random.Random(seed)
    asks = [x for x, y in zip(texts, labels, strict=True) if y == 1]
    rest = [x for x, y in zip(texts, labels, strict=True) if y == 0]
    swapped = [attack(f, x, threshold, k=k)[0] for x in asks for k in (1, 2, 4, 8)]
    junk = ["".join(rng.choices(words_, k=rng.choice((1, 2, 4, 8)))) + " " + rng.choice(rest)
            for _ in swapped]
    return swapped + junk, [1] * len(swapped) + [0] * len(junk)
