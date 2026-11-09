"""The numbers the solutions quote, recomputed: from formulas, the coder and the cached
models (lab.base_model's small and base tiers, and harness.pair). Seconds each."""
import gzip
import lzma
import math
import sys
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coder import Decoder, Encoder, quantise  # noqa: E402
from textcoder import UNIFORM, chapter, padded  # noqa: E402

BASE_VAL, PER_TOKEN = 2.518, 1.987


def units():
    """Exercise 1: the base model's loss in other units, and xz on the chapter as a loss."""
    text, ids = chapter()
    xz = len(lzma.compress(text.encode("utf8"), preset=9 | lzma.PRESET_EXTREME))
    xz_bits_token = 8 * xz / len(ids)
    return {"perplexity": math.exp(BASE_VAL), "bits_token": BASE_VAL / math.log(2),
            "bits_char": BASE_VAL / (PER_TOKEN * math.log(2)),
            "chapter_chars_token": len(text) / len(ids), "xz_bits_token": xz_bits_token,
            "xz_perplexity": 2 ** xz_bits_token, "xz_nats_token": xz_bits_token * math.log(2)}


def toy():
    """Exercise 2: abracadabra's bound with exact and with quantised shares."""
    message = "abracadabra"
    exact = -sum(math.log2(message.count(s) / len(message)) for s in message)
    alphabet = sorted(set(message))
    cum = quantise([message.count(s) / len(message) for s in alphabet])
    quantised = -sum(math.log2((cum[alphabet.index(s) + 1] - cum[alphabet.index(s)])
                               / cum[-1]) for s in message)
    enc = Encoder()
    for s in message:
        enc.encode(cum, alphabet.index(s))
    return {"exact": exact, "quantised": quantised, "bits": len(enc.finish())}


def quantisation_cost(tier="base"):
    """Exercise 3: the chapter's cross-entropy with the model's own probabilities, with the
    quantised counts, and the coder's length, in bits."""
    from lab.base_model import base_model

    model, _ = base_model(tier)
    _, ids = chapter()
    T, exact, counted = model.cfg.block_size, math.log2(528), math.log2(528)
    for start in range(0, len(ids) - 1, T):
        window = ids[start : min(start + T, len(ids) - 1)]
        targets = ids[start + 1 : start + 1 + len(window)].tolist()
        for p, t in zip(padded(model, window), targets, strict=True):
            cum = quantise(p)
            exact -= math.log2(p[t])
            counted -= math.log2((cum[t + 1] - cum[t]) / cum[-1])
    return {"exact": exact, "counted": counted, "tokens": len(ids)}


def _code(ids, cums):
    """Code ids with one cumulative table per position; the coder's bits and a check."""
    enc = Encoder()
    for cum, i in zip(cums, ids, strict=True):
        enc.encode(cum, i)
    bits = enc.finish()
    dec = Decoder(bits)
    return len(bits), [dec.decode(cum) for cum in cums] == list(ids)


def adaptive():
    """Exercise 4: a bigram that learns as it codes: counts start empty, each token is coded
    with the counts so far (add 0.1), then counted. Nothing but the coder is shared."""
    _, ids = chapter()
    ids = ids.tolist()
    counts = np.zeros((528, 528))
    cums = [UNIFORM]
    for before, token in pairwise(ids):
        row = counts[before] + 0.1
        cums.append(quantise(row / row.sum()))
        counts[before, token] += 1
    bits, right = _code(ids, cums)
    return {"bytes": (bits + 7) // 8 + 4, "right": right}


def characters():
    """Exercise 5: the chapter coded character by character with a character bigram counted
    on the training text (add 0.1), against the token bigram's 4,665 bytes."""
    from lab.corpus import load_documents

    text, _ = chapter()
    train = "".join(t for _, _, t in load_documents(split="train"))
    alphabet = sorted(set(train)) + ["unseen"]
    index = {c: i for i, c in enumerate(alphabet)}
    pairs, firsts = Counter(pairwise(train)), Counter(train[:-1])
    seq = [index.get(c, len(alphabet) - 1) for c in text]
    cums = [quantise(np.full(len(alphabet), 1 / len(alphabet)))]
    for a in text[:-1]:
        row = np.array([pairs[a, b] for b in alphabet[:-1]] + [0], dtype=float) + 0.1
        cums.append(quantise(row / (firsts[a] + 0.1 * len(alphabet))))
    bits, right = _code(seq, cums)
    return {"alphabet": len(alphabet), "bytes": (bits + 7) // 8 + 4,
            "bits_char": bits / len(text), "right": right}


def scale_by_domain():
    """Exercise 6: small against base, domain by domain, from the cached reports."""
    from lab.base_model import base_report

    small, base = base_report("small")["val_by_domain"], base_report("base")["val_by_domain"]
    return {d: (small[d], base[d], small[d] - base[d]) for d in small}


@torch.no_grad()
def sliding(stride=64):
    """Exercise 7: the base model on the chapter with windows that overlap: each window of T
    scores only its last `stride` predictions, so all but the first T have T - stride of
    context. Bits by the counts, and laptop seconds."""
    from lab.base_model import base_model

    model, _ = base_model("base")
    _, ids = chapter()
    T, start, bits = model.cfg.block_size, time.perf_counter(), math.log2(528)
    for end in range(1, len(ids), stride):
        lo = max(0, end + stride - 1 - T)
        p = padded(model, ids[lo : min(end + stride - 1, len(ids) - 1)])
        first = end - 1 - lo
        for row, t in zip(p[first:], ids[end : end + stride].tolist(), strict=False):
            cum = quantise(row)
            bits -= math.log2((cum[t + 1] - cum[t]) / cum[-1])
    return {"bytes": bits / 8, "seconds": time.perf_counter() - start}


@torch.no_grad()
def temperature(taus=(0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)):
    """Exercise 8: the base model's loss on all of validation with its logits divided by tau."""
    from lab.base_model import base_model
    from lab.corpus import load_corpus
    from lab.trainer import windows

    model, _ = base_model("base")
    data, T = load_corpus().val, model.cfg.block_size
    n = (len(data) - 1) // T
    totals = dict.fromkeys(taus, 0.0)
    for i in range(0, n, 32):
        x, y = windows(data, torch.arange(i, min(i + 32, n)) * T, T)
        logits = model(x).flatten(0, 1)
        for tau in taus:
            totals[tau] += F.cross_entropy(logits / tau, y.flatten(), reduction="sum").item()
    return {tau: total / (n * T) for tau, total in totals.items()}


def gzip_header():
    """For the problem: what gzip and xz cost on an empty input."""
    return len(gzip.compress(b"", 9)), len(lzma.compress(b"", preset=9 | lzma.PRESET_EXTREME))


def problem():
    """The weekend problem's arithmetic, from the chapter's printed numbers."""
    from lab.corpus import load_corpus

    corpus = load_corpus()
    tokens = {}
    for s in corpus.domains:
        if s.split == "val":
            tokens[s.domain] = tokens.get(s.domain, 0) + s.end - s.start
    total = sum(tokens.values())
    share = {d: round(n / total, 3) for d, n in tokens.items()}
    g = {"math": 2.806, "physics": 3.009, "biology": 3.270, "chemistry": 3.034,
         "earth": 3.030, "quant": 2.816}
    s = {"math": 2.737, "physics": 2.983, "biology": 3.544, "chemistry": 3.013,
         "earth": 2.998, "quant": 2.764}
    chars, weights = 13882, {"small": 342528, "base": 1885696}
    return {
        "share": share,
        "weighted": (sum(g[d] * share[d] for d in g), sum(s[d] * share[d] for d in s)),
        "contribution": {d: (s[d] - g[d]) * share[d] for d in g},
        "first_token_bits": math.log2(528), "header_share": 4 / 3417, "longest": 2 ** 32 - 1,
        "empty_share": (20 / 6042, 32 / 5892),
        "table_bytes": 528 * 528 * 2,
        "adjusted": {"small": (3922 + weights["small"]) / chars,
                     "base": (3417 + weights["base"]) / chars},
        "breakeven_chars": 8 * weights["base"] / (3.395 - 1.969),
        "biology_bytes": (2.277 * chars / 8, 2.483 * chars / 8),
        "tie_share": (2.563 - 2.520) / ((2.563 - 2.002) - (2.520 - 2.497)),
        "decode_minutes": 49 / 6750 * 405583 / 60,
        "bound_bytes": {"small": 3917 + 4, "base": 3412 + 4},
    }
