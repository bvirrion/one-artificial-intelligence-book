"""Verifying correct inference, Book 10 ch. 25: logits with a tolerance, golden vectors, tests on samples, probes.

    report = logit_parity(reference, candidate, texts, tol=1e-4)   # each path: ids (1, T) -> logits (T, V)
    counts = next_token_counts(draw, 20_000, seed=3)                # draw(n, generator) -> n token ids
    stat, dof, p = two_sample_chi2(counts_a, counts_b)
    n = samples_needed(p_a, p_b, alpha=0.01, power=0.9)             # draws of each side
    keep = holm(pvalues, alpha=0.01)                                # which of many tests still reject

Parity compares logits on the same text, every position at once (teacher forcing), so that one changed token does
not change everything after it. A path is a function of the ids; full(model), cached(model) and padded(model) are
the paths of this chapter's steps. Bits, logits within a tolerance, and the top token are three different
questions: report() answers all three. The tests on samples are for black boxes, which give tokens and no logits:
two_sample_chi2 pools the tokens that both sides draw fewer than min_expected times on average into one bin, as
chapter 6 pooled its rare tokens. samples_needed uses the noncentral chi-squared approximation of the statistic's
law under a difference, n * sum((p - q)^2 / (p + q)) for n draws of each side; a simulation checks it in the steps.
"""
import hashlib

import numpy as np
import torch
from scipy.stats import chi2, chi2_contingency, ncx2

from lab.kv import SPECIALS, KVCache, forward_cached

ALLOWED = [i for i in range(528) if i not in SPECIALS]


def full(model):
    """The reference path: one forward over every position."""
    def logits(ids):
        with torch.no_grad():
            return model(ids)[0]
    return logits


def cached(model, chunk=1, kv_dtype=None):
    """lab.kv's path, chunk tokens per call; kv_dtype rounds every stored key and value (torch.float16, say)."""
    def logits(ids):
        cache, out = KVCache(model.cfg), []
        for start in range(0, ids.shape[1], chunk):
            out.append(forward_cached(model, ids[:, start:start + chunk], cache)[0])
            if kv_dtype is not None:
                for t in (cache.keys, cache.values):
                    t[:, :, :, start:start + chunk] = t[:, :, :, start:start + chunk].to(kv_dtype).float()
        return torch.cat(out)
    return logits


def padded(model, prompt=8, width=24):
    """Chapter 9's bug, teacher-forced: the text's first prompt tokens batched with a longer row, padded on the right
    to width with token 0, then the rest of the text one token at a time at the batch's shared position."""
    def logits(ids):
        other = torch.arange(ids.shape[1] + width - prompt)[None] % 512  # any text, longer by the padding
        cache = KVCache(model.cfg, batch_size=2)
        first = torch.cat([ids[:, :prompt], torch.zeros(1, width - prompt, dtype=torch.long)], dim=1)
        out = [forward_cached(model, torch.cat([first, other[:, :width]]), cache)[0, :prompt]]
        for t in range(prompt, ids.shape[1]):
            step = torch.cat([ids[:, t:t + 1], other[:, width + t - prompt:width + t - prompt + 1]])
            out.append(forward_cached(model, step, cache)[0])
        return torch.cat(out)
    return logits


def report(a, b, tol):
    """Three questions about two logit tensors (T, V): same bits, every logit within tol, same top token."""
    diff = (a - b).abs().max().item()
    top = (a[:, ALLOWED].argmax(dim=1) != b[:, ALLOWED].argmax(dim=1)).sum().item()
    return {"bits": torch.equal(a, b), "max": diff, "within": diff <= tol, "flips": int(top), "positions": len(a)}


def logit_parity(reference, candidate, texts, tol):
    """report() over several texts: bits and within for all of them, the largest difference, the flips summed."""
    parts = [report(reference(ids), candidate(ids), tol) for ids in texts]
    return {"bits": all(r["bits"] for r in parts), "max": max(r["max"] for r in parts),
            "within": all(r["within"] for r in parts), "flips": sum(r["flips"] for r in parts),
            "positions": sum(r["positions"] for r in parts)}


def digest(logits, decimals=None):
    """A sha256 of the logits' float32 bytes, or of the logits rounded to decimals first: 16 hex digits."""
    x = logits.detach().float().numpy()
    data = x.tobytes() if decimals is None else np.round(x, decimals).tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def next_token_counts(draw, n, seed, vocab=528):
    """How often each id comes out of n draws; draw(n, generator) returns a tensor of n ids."""
    return torch.bincount(draw(n, torch.Generator().manual_seed(seed)), minlength=vocab)


def pooled(a, b, min_expected=5):
    """A (2, k) table: ids expected min_expected times a side apart, the rest pooled."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    big = (a + b) / 2 >= min_expected
    table = np.stack([a[big], b[big]])
    if (~big).any() and (a[~big].sum() + b[~big].sum()) > 0:
        table = np.column_stack([table, [a[~big].sum(), b[~big].sum()]])
    return table


def two_sample_chi2(a, b, min_expected=5):
    """Pearson's chi-squared test that two sets of counts share one law: (stat, dof, p)."""
    table = pooled(a, b, min_expected)
    if table.shape[1] < 2:
        return 0.0, 0, 1.0
    stat, p, dof, _ = chi2_contingency(table, correction=False)
    return float(stat), int(dof), float(p)


def power(p, q, n, alpha=0.01, min_expected=5):
    """The chance two_sample_chi2 rejects at alpha, n draws from p and n from q: a model."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    big = n * (p + q) / 2 >= min_expected
    pp, qq = np.append(p[big], p[~big].sum()), np.append(q[big], q[~big].sum())
    keep = pp + qq > 0
    pp, qq = pp[keep], qq[keep]
    dof = len(pp) - 1
    if dof < 1:
        return alpha
    lam = n * ((pp - qq) ** 2 / (pp + qq)).sum()
    return float(ncx2.sf(chi2.isf(alpha, dof), dof, lam))


def samples_needed(p, q, alpha=0.01, power_wanted=0.9, most=10**9):
    """The fewest draws a side with power(p, q, n, alpha) >= power_wanted: double, bisect."""
    lo, hi = 1, 16
    while power(p, q, hi, alpha) < power_wanted:
        lo, hi = hi, hi * 2
        if hi > most:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(p, q, mid, alpha) >= power_wanted else (mid, hi)
    return hi


def holm(pvalues, alpha=0.01):
    """Holm's correction: which of m tests reject, at most alpha chance of any false alarm."""
    order = np.argsort(pvalues)
    reject = np.zeros(len(pvalues), dtype=bool)
    for rank, i in enumerate(order):
        if pvalues[i] > alpha / (len(pvalues) - rank):
            break
        reject[i] = True
    return reject.tolist()
