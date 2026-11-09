"""What the chapter claims, and each check rejecting a broken version: the integer coder
round-trips any message within a few bits of its bound (mutants: an encoder that drops its
pending bits, a decoder without the middle case); quantised counts are each at
least 1 and sum to the total; a padded window's row depends only on the tokens up to it, so
encoder and decoder agree (mutant: the naive batched and growing pair, which drifts); the
model-driven coder round-trips a text on an untrained model; token losses average to
full_loss; frequency ranks and buckets cover every token."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.base_model import TINY, full_loss
from lab.gpt import GPT

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import coder  # noqa: E402
from coder import Decoder, Encoder, from_bytes, quantise, to_bytes  # noqa: E402
from slices import BUCKETS, by_bucket, ranks, token_losses  # noqa: E402
from textcoder import batched, decode, encode, growing, padded  # noqa: E402


def message(n, seed=0, k=20):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(k, 0.3))
    cum = quantise(p)
    share = np.diff(cum) / cum[-1]
    return cum, rng.choice(k, size=n, p=share).tolist(), share


def roundtrip(cum, symbols, enc_cls=Encoder, dec_cls=Decoder):
    enc = enc_cls()
    for s in symbols:
        enc.encode(cum, s)
    bits = enc.finish()
    dec = dec_cls(from_bytes(to_bytes(bits)))
    return bits, [dec.decode(cum) for _ in symbols]


@pytest.mark.parametrize("n,seed", [(1, 0), (50, 1), (3000, 2)])
def test_roundtrip_within_the_bound(n, seed):
    cum, symbols, share = message(n, seed)
    bits, back = roundtrip(cum, symbols)
    bound = -sum(math.log2(share[s]) for s in symbols)
    assert back == symbols and bound <= len(bits) <= bound + 3


def test_rarest_symbol_and_quantise():
    cum = quantise(np.r_[np.full(527, 1e-9), 1.0])
    freq = np.diff(cum)
    assert cum[-1] == coder.TOTAL and freq.min() == 1
    assert roundtrip(cum, [0] * 500 + [527] * 3)[1] == [0] * 500 + [527] * 3


class NoPending(Encoder):
    """Mutant: the middle case narrows without counting a pending bit."""

    def _emit(self, bit):
        self.bits.append(bit)
        self.pending = 0


class NoQuarter(Decoder):
    """Mutant: a decoder without the middle case, out of step with its encoder."""

    def decode(self, cum):
        before = coder.QUARTER
        coder.QUARTER = 0  # never takes the middle branch
        try:
            return super().decode(cum)
        finally:
            coder.QUARTER = before


def test_mutant_coders_fail():
    cum, symbols, _ = message(3000, 3)
    assert roundtrip(cum, symbols, enc_cls=NoPending)[1] != symbols
    assert roundtrip(cum, symbols, dec_cls=NoQuarter)[1] != symbols


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_padded_rows_ignore_the_future(tiny):
    T = tiny.cfg.block_size
    ids = torch.randint(0, 512, (T,))
    full = padded(tiny, ids)
    for t in (1, 5, T - 1):
        assert np.array_equal(padded(tiny, ids[:t]), full[:t])


def test_model_coder_roundtrip_and_the_naive_pair(tiny):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 512, (3 * tiny.cfg.block_size + 5,), generator=g)
    assert decode(tiny, encode(tiny, ids)) == ids.tolist()
    T = tiny.cfg.block_size
    together = batched(tiny, ids)[: T - 1]
    alone = np.stack([growing(tiny, ids[: t + 1]) for t in range(T - 1)])
    assert np.abs(together - alone).max() < 1e-4  # the same model, up to rounding


def test_token_losses_average_to_full_loss(tiny):
    data = torch.randint(0, 512, (2000,), generator=torch.Generator().manual_seed(2))
    losses, targets, at = token_losses(tiny, data)
    assert math.isclose(losses.mean().item(), full_loss(tiny, data), rel_tol=1e-5)
    assert at.max() == tiny.cfg.block_size - 1 and len(targets) == len(losses)
    rank = ranks(data)
    assert sorted(rank.tolist()) == list(range(528))
    cut = by_bucket(losses, targets, rank)
    assert math.isclose(sum(share for _, share in cut.values()), 1.0, rel_tol=1e-6)
    assert set(cut) == set(BUCKETS)
