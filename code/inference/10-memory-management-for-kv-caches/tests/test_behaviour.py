"""Chapter 10's steps do what the prose says: parity through a table, the staged corruptions, the leak, the policies."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.export import latency_model
from lab.kv import generate_cached
from lab.paged import BlockPool, Sequence, forward_paged, generate_paged

STEPS = Path(__file__).resolve().parents[1] / "steps"


def run(step):
    return subprocess.run([sys.executable, str(STEPS / step)], capture_output=True, text=True, cwd=STEPS.parent)


@pytest.fixture(scope="module")
def model():
    return latency_model()


def test_scrambled_table_parity(model):
    pool, seq = BlockPool(model.cfg, 8, 16), Sequence()
    pool.free = [5, 2, 7, 0, 3, 6, 1, 4]
    prompt = [100 + i for i in range(13)]
    assert generate_paged(model, prompt, 40, seq, pool) == generate_cached(
        model, torch.tensor([prompt]), 40, temperature=0)[0, 13:].tolist()


def test_shared_block_needs_copy_on_write(model):
    prompt = [200 + i for i in range(41)]
    for cow in (True, False):
        pool, shared = BlockPool(model.cfg, 16, 16, copy_on_write=cow), Sequence()
        forward_paged(model, torch.tensor([prompt]), shared, pool)
        seqs = [pool.fork(shared), pool.fork(shared)]
        shared.release(pool)
        logits = [forward_paged(model, torch.tensor([[q]]), s, pool)[0, -1] for q, s in zip((7, 9), seqs, strict=True)]
        step = forward_paged(model, torch.tensor([[5]]), seqs[0], pool)
        clean_pool, clean = BlockPool(model.cfg, 16, 16), Sequence()
        forward_paged(model, torch.tensor([prompt + [7]]), clean, clean_pool)
        same = torch.allclose(step, forward_paged(model, torch.tensor([[5]]), clean, clean_pool), atol=1e-5)
        assert same == cow and len(logits) == 2
        assert pool.copies == (1 if cow else 0)


@pytest.mark.reference
def test_leak_crashes_at_the_predicted_request():
    r = run("s10_refcount_leak.py")
    assert r.returncode != 0 and "MemoryError: no free KV block: all 64 are referenced" in r.stderr
    assert "after request 160: 0 blocks free" in r.stdout


def test_policies_order():
    out = run("s13_full.py").stdout.splitlines()[1:]
    flight = [float(line.split()[-3]) for line in out]
    preempted = [int(line.split()[-2].replace(",", "")) for line in out]
    assert flight[0] < flight[1] < flight[2] and preempted[:2] == [0, 0] and preempted[2] > 0


def test_eviction_never_takes_a_referenced_block(model):
    pool = BlockPool(model.cfg, 4, 4)
    a = Sequence()
    forward_paged(model, torch.tensor([[1] * 8]), a, pool)
    pool.register(a, ["h0", "h1"])
    b = Sequence()
    forward_paged(model, torch.tensor([[2] * 8]), b, pool)
    with pytest.raises(MemoryError):
        forward_paged(model, torch.tensor([[3]]), b, pool)
    assert sorted(a.table + b.table) == [0, 1, 2, 3]
