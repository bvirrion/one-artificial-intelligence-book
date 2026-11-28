"""What chapter 14's steps claim that holds on any machine, under Triton's interpreter: the
causal kernel passes the acceptance test on a sample of shapes and tiles; the off-by-one kernel
writes past the end only where T is not a multiple of the tile; every mutant is caught; the
interpreter's counts equal the traffic model; the backward matches autograd."""
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1",
                                reason="the kernels run under Triton's interpreter")
SAMPLE = [(2, T, 32) for T in (1, 7, 31, 32, 33, 64, 100, 128, 130)] + [(3, 17, 16), (3, 64, 64)]


def test_causal_kernel_passes():
    from acceptance import accept
    from s03_causal import attention
    for bm, bn in ((32, 32), (16, 64), (64, 16)):
        failed, worst, _ = accept(lambda q, k, v, o, bm=bm, bn=bn: attention(q, k, v, o, bm, bn),
                                  shapes=SAMPLE)
        assert not failed and worst < 1e-5


def test_off_by_one_writes_past_the_end_only_off_the_tiles():
    from acceptance import check
    from s04_off_by_one import attention
    for T in (32, 64, 96, 128):
        assert check(attention, (2, T, 32))[1]
    for T in (1, 33, 100, 130):
        diff, untouched = check(attention, (2, T, 32))
        assert diff < 1e-5 and not untouched


def test_every_mutant_caught():
    from acceptance import accept
    from mutants import MUTANTS, mutant
    for name in MUTANTS:
        assert accept(mutant(name), shapes=SAMPLE)[0], name


def test_counts_equal_model():
    import s06_count
    from s03_causal import attention
    from triton.runtime.interpreter import InterpreterBuilder
    saved = InterpreterBuilder.create_masked_load, InterpreterBuilder.create_masked_store
    InterpreterBuilder.create_masked_load = s06_count.counted_load
    InterpreterBuilder.create_masked_store = s06_count.counted_store
    try:
        for T, bm, bn in ((5, 32, 32), (32, 32, 32), (77, 32, 32), (130, 128, 64), (300, 128, 64)):
            s06_count.COUNT.update(read=0, written=0, addresses=set())
            q, k, v = torch.randn(3, 1, T, 16).unbind(0)
            attention(q, k, v, torch.empty_like(q), bm, bn)
            total = s06_count.COUNT["read"] + s06_count.COUNT["written"]
            assert total == s06_count.kernel_bytes(T, 16, bm, bn)       # pb_report's chosen tile
    finally:
        InterpreterBuilder.create_masked_load, InterpreterBuilder.create_masked_store = saved


def test_backward_matches_autograd():
    from s01_reference import gpt_lines
    from s09_backward import FlashAttention
    q, k, v, do = (torch.randn(2, 45, 32, generator=torch.Generator().manual_seed(i))
                   for i in range(4))
    mine = torch.autograd.grad(FlashAttention.apply(q.requires_grad_(), k.requires_grad_(),
                                                    v.requires_grad_()), (q, k, v), do)
    out = torch.empty_like(q)
    gpt_lines(q, k, v, out)
    theirs = torch.autograd.grad(out, (q, k, v), do)
    assert all((a - b).abs().max() < 1e-4 for a, b in zip(mine, theirs, strict=True))
