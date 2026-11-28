"""Exact checks behind the answers of Book 21, chapter 15: each one-minute estimate recomputed exactly, with
lab.accounting where it applies (parameters, forward FLOPs, training memory), and a seeded Monte Carlo of a run's
cost under uncertain inputs."""
from types import SimpleNamespace

import numpy as np
from lab import accounting as acc

# The chapter's assumed accelerator and prices.
PEAK = 1e15
BANDWIDTH = 3e12
PRICE = 2.0  # dollars per accelerator-hour
MFU = 0.4


def config(d, layers, heads, vocab=50_000, block=2048, ff_mult=4):
    return SimpleNamespace(d=d, layers=layers, heads=heads, head_d=d // heads, vocab_size=vocab, block_size=block,
                           ff_mult=ff_mult)


def rule_params(d, layers, vocab=50_000, untied=True):
    """12 L d^2 for the blocks, plus the token embedding and, if untied, the head."""
    return 12 * layers * d * d + (2 if untied else 1) * vocab * d


def exact_params(cfg):
    return acc.parameters(cfg)["total"]


def train_flops(params, tokens):
    return 6 * params * tokens


def run_seconds(flops, accelerators, mfu=MFU, peak=PEAK):
    return flops / (accelerators * mfu * peak)


def forward_flops_split(cfg, T):
    """lab.accounting's forward FLOPs per token, its attention-score share, and the 2N estimate per token."""
    f = acc.flops(cfg, T)
    d_h, h, n = cfg.head_d, cfg.heads, cfg.layers
    scores = n * (2 * h * T * T * d_h + h * T * T + 3 * h * T * T + 2 * h * T * T * d_h)
    return f["total"] / T, scores / f["total"], 2 * exact_params(cfg)


def train_memory(cfg, B, T, dtype_bytes=2):
    """lab.accounting's training-step bytes at dtype_bytes per value (no recomputation, scores stored)."""
    return acc.memory_bytes(cfg, B, T, dtype_bytes=dtype_bytes)


def cost_interval(flops, accelerators=4096, n=200_000, seed=0):
    """Seeded Monte Carlo of a run's cost: MFU uniform on [0.30, 0.50], price uniform on [1.5, 3.0] dollars an hour,
    overhead for failures and restarts uniform on [5 %, 20 %]. Returns the 5th, 50th and 95th percentiles in
    dollars and the extremes of the three ranges."""
    rng = np.random.default_rng(seed)
    mfu = rng.uniform(0.30, 0.50, n)
    price = rng.uniform(1.5, 3.0, n)
    over = rng.uniform(0.05, 0.20, n)
    cost = flops / (mfu * PEAK) / 3600 * price * (1 + over)
    low = flops / (0.5 * PEAK) / 3600 * 1.5 * 1.05
    high = flops / (0.3 * PEAK) / 3600 * 3.0 * 1.20
    return np.percentile(cost, [5, 50, 95]), low, high


def tokens_per_s_decode(weight_bytes, accelerators, batch, bandwidth=BANDWIDTH):
    """Memory-bound decoding: one step reads each accelerator's share of the weights."""
    step = weight_bytes / accelerators / bandwidth
    return batch / step, step


def per_million(tokens_per_s_per_accelerator, utilisation=0.6, price=PRICE):
    return price / (tokens_per_s_per_accelerator * 3600 * utilisation) * 1e6
