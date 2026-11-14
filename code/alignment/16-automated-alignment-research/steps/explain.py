"""Chapter 16's automated interpretability, all of it programs: no language model writes or
reads an explanation here. A feature of chapter 6's dictionary is explained by a rule about
the current token and the one before it; the simulator predicts the feature's activation from
the rule; the score is the correlation of prediction and activation on held-out text.

    Codes(split, windows, seed)             each position's codes, its token, the one before
    match(rule, cur, prev)                  where the rule says the feature fires
    explain(a, cur, prev, kinds, random)    the best rule, and its score on its own contexts
    score(rule, a, cur, prev, where)        the explanation score on held-out positions
    say(tok, rule)                          the rule in words
"""
import sys
from pathlib import Path

import numpy as np
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.interp import collect

CH6 = Path(__file__).resolve().parents[2] / "06-sparse-autoencoders" / "steps"
sys.path.insert(0, str(CH6))
from dictionary import SITE, dictionary  # noqa: E402


class Codes:
    """The dictionary's codes at every position of `windows` windows of one split."""

    def __init__(self, split="train", windows=256, seed=1):
        model, self.tok = base_model("base")
        corpus, sae = load_corpus("base"), dictionary(m=1024, k=16)
        data = corpus.train if split == "train" else corpus.val
        acts, ids = collect(model.eval(), data, SITE, windows, seed=seed)
        with torch.no_grad():
            self.codes = torch.cat([sae.encode(x) for x in acts.split(4096)]).numpy()
        self.cur = ids.flatten().numpy()
        first = np.full((ids.shape[0], 1), -1)  # no token before a window's first
        self.prev = np.concatenate([first, ids[:, :-1].numpy()], 1).flatten()


def match(rule, cur, prev):
    """True where the rule fires: ("token", S) cur in S; ("after", S) prev in S;
    ("pair", S) (prev, cur) in S."""
    kind, alternatives = rule
    if kind == "token":
        return np.isin(cur, list(alternatives))
    if kind == "after":
        return np.isin(prev, list(alternatives))
    hit = np.zeros(len(cur), dtype=bool)
    for u, t in alternatives:
        hit |= (prev == u) & (cur == t)
    return hit


def correlation(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return 0.0 if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


def contexts(a, top=50, random=50, seed=0):
    """The positions an explanation is written from or scored on: the top activations, and
    `random` positions drawn at random."""
    best = np.argsort(-a, kind="stable")[:top]
    drawn = np.random.default_rng(seed).choice(len(a), random, replace=False)
    return np.concatenate([best[a[best] > 0], drawn])


def explain(a, cur, prev, kinds=("token", "after"), random=50, size=3, seed=0):
    """(rule, score on its own contexts): for each kind, alternatives taken from the top
    contexts are added one at a time while they raise the correlation, at most `size`."""
    seen = contexts(a, random=random, seed=seed)
    top = seen[:-random]
    best, best_score = None, -2.0
    for kind in kinds:
        if kind == "token":
            pool = set(cur[top].tolist())
        elif kind == "after":
            pool = set(prev[top].tolist()) - {-1}
        else:
            pool = {(u, t) for u, t in zip(prev[top].tolist(), cur[top].tolist(), strict=True)
                    if u >= 0}
        chosen, score = frozenset(), -2.0
        for _ in range(size):
            trials = [(correlation(match((kind, chosen | {c}), cur[seen], prev[seen]),
                                   a[seen]), c) for c in sorted(pool - chosen)]
            if not trials or max(trials)[0] <= score + 1e-9:
                break
            score, c = max(trials)
            chosen = chosen | {c}
        if score > best_score:
            best, best_score = (kind, chosen), score
    return best, best_score


def score(rule, a, cur, prev, where="sample", seed=1):
    """The explanation score on held-out codes: the correlation of the simulated activation
    (1 where the rule fires, else 0) with the real one, on the top 50 and 50 random positions
    ("sample"), or on every position ("all")."""
    seen = contexts(a, seed=seed) if where == "sample" else np.arange(len(a))
    return correlation(match(rule, cur[seen], prev[seen]), a[seen])


def say(tok, rule):
    kind, alternatives = rule
    if kind == "pair":
        words = [repr(tok.decode([u]) + "|" + tok.decode([t]))
                 for u, t in sorted(alternatives)]
    else:
        words = [repr(tok.decode([t])) for t in sorted(alternatives)]
    return f"{kind} " + " or ".join(words)
