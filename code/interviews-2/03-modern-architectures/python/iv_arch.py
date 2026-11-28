"""Seeded mechanics behind the answers of Book 21, chapter 3: routers and their loads, a fixed-size state against
softmax attention on associative recall, decay in low precision, the weight a softmax must put somewhere, and
parameter counts of configurations given as numbers."""
import math

import numpy as np
import torch


# ---------------------------------------------------------------- routers
def route(tokens: int, experts: int, k: int, skew: float, seed: int = 0) -> np.ndarray:
    """Top-k choices of a router whose logits are Gaussian noise plus a fixed preference: expert e gets
    skew * (experts - 1 - e) / (experts - 1) added, so expert 0 is the most favoured."""
    rng = np.random.default_rng(seed)
    bias = skew * (experts - 1 - np.arange(experts)) / (experts - 1)
    logits = rng.standard_normal((tokens, experts)) + bias
    return np.argsort(-logits, axis=1)[:, :k]


def loads(choice: np.ndarray, experts: int) -> np.ndarray:
    return np.bincount(choice.ravel(), minlength=experts)


def dropped_share(choice: np.ndarray, experts: int, factor: float) -> float:
    """Share of token-expert assignments over capacity, with capacity = factor * tokens * k / experts."""
    tokens, k = choice.shape
    cap = math.floor(factor * tokens * k / experts)
    load = loads(choice, experts)
    return float(np.clip(load - cap, 0, None).sum() / (tokens * k))


def straggler(choice: np.ndarray, experts: int) -> float:
    """The most loaded expert's load over the mean load: the slowdown of a dropless layer whose step waits for it."""
    load = loads(choice, experts)
    return float(load.max() / load.mean())


def experts_touched(batch: int, experts: int = 8, k: int = 2) -> float:
    """Expected number of distinct experts a batch of tokens uses, each token choosing k of them uniformly."""
    miss = math.comb(experts - 1, k) / math.comb(experts, k)
    return experts * (1 - miss**batch)


def experts_touched_sim(batch: int, experts: int = 8, k: int = 2, trials: int = 20_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(trials):
        picks = rng.random((batch, experts)).argsort(axis=1)[:, :k]
        total += len(np.unique(picks))
    return total / trials


# ---------------------------------------------------------------- recall from a fixed state
def recall(pairs: int, d: int, how: str, beta: float = 8.0, trials: int = 20, seed: int = 0) -> float:
    """Store `pairs` random unit key-value pairs, then query each key and decode the value as the nearest of the
    stored values. how="state": a linear-attention state S = sum v k^T, read as S q (d*d numbers, any length);
    how="softmax": softmax attention over the stored keys at inverse temperature beta * sqrt(d)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        k = rng.standard_normal((pairs, d))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        v = rng.standard_normal((pairs, d))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        if how == "state":
            out = k @ (v.T @ k).T  # row j: S k_j with S = V^T K
        else:
            s = beta * math.sqrt(d) * (k @ k.T)
            w = np.exp(s - s.max(1, keepdims=True))
            out = (w / w.sum(1, keepdims=True)) @ v
        hits += int((np.argmax(out @ v.T, axis=1) == np.arange(pairs)).sum())
    return hits / (trials * pairs)


def crosstalk_sd(pairs: int, d: int) -> float:
    """Standard deviation of the noise S k_j - v_j along each coordinate, for random unit keys: about sqrt((pairs-1)/d)
    in units of a value's coordinate scale 1/sqrt(d), so the signal-to-noise ratio is sqrt(d / (pairs - 1))."""
    return math.sqrt((pairs - 1) / d)


# ---------------------------------------------------------------- decay in low precision
def decayed(a: float, steps: int, dtype) -> float:
    """A state that starts at 1 and is multiplied by `a`, stored in `dtype`, at every step."""
    x = torch.tensor(1.0, dtype=dtype)
    da = torch.tensor(a, dtype=dtype)
    for _ in range(steps):
        x = x * da
    return float(x)


# ---------------------------------------------------------------- where a softmax puts weight it does not want to use
def sink_weight(scores: np.ndarray, sink: float | None) -> tuple[float, float]:
    """Weights of a row with no relevant key. Returns (largest weight on a real key, weight on the sink)."""
    s = scores if sink is None else np.append(scores, sink)
    w = np.exp(s - s.max())
    w /= w.sum()
    return float(w[: len(scores)].max()), (0.0 if sink is None else float(w[-1]))


# ---------------------------------------------------------------- configurations given as numbers
def count(d, layers, heads, kv_heads, vocab, tied, dense_ff=0, experts=0, expert_ff=0, shared=0, dense_layers=None):
    """Pre-norm decoder, RMSNorm, no biases, gated feed-forward layers. dense_layers: how many blocks are dense (all
    if experts == 0). Returns total and active (top-k routed experts given separately) building blocks."""
    dh = d // heads
    attn = 2 * d * d + 2 * d * kv_heads * dh
    ffn = 3 * d * dense_ff
    expert = 3 * d * expert_ff
    router = d * experts
    n_dense = layers if experts == 0 else (dense_layers or 0)
    n_moe = layers - n_dense
    tables = vocab * d * (1 if tied else 2)
    return {"attn": attn, "ffn": ffn, "expert": expert, "router": router, "n_dense": n_dense, "n_moe": n_moe,
            "tables": tables, "dense_block": attn + ffn + 2 * d,
            "moe_block": attn + (experts + shared) * expert + router + 2 * d}


def totals(c: dict, d: int, k: int = 0, shared: int = 0, experts: int = 0) -> tuple[int, int]:
    total = c["n_dense"] * c["dense_block"] + c["n_moe"] * c["moe_block"] + c["tables"] + d
    active_moe = c["attn"] + (k + shared) * c["expert"] + c["router"] + 2 * d
    active = c["n_dense"] * c["dense_block"] + c["n_moe"] * active_moe + c["tables"] + d
    return total, active


def kv_bytes(layers: int, kv_heads: int, dh: int, nbytes: int = 2) -> int:
    return 2 * layers * kv_heads * dh * nbytes


def lognormal_shares(median: float, sigma: float, at: float) -> tuple[float, float]:
    """Share of documents, and share of tokens, in documents of at least `at` tokens, for log-normal lengths."""
    from scipy.stats import norm

    z = (math.log(at) - math.log(median)) / sigma
    return float(1 - norm.cdf(z)), float(1 - norm.cdf(z - sigma))
