"""lab.paged: attention through a block table equals lab.kv's, sharing and copy on write keep each sequence's own
tokens, and the pool hands every block back."""
import pytest
import torch
from lab.export import latency_model
from lab.kv import generate_cached
from lab.paged import BlockPool, Sequence, forward_paged, generate_paged

PROMPT = [100 + (7 * i) % 300 for i in range(21)]


@pytest.fixture(scope="module")
def model():
    return latency_model()


def alone(model, ids, n):
    return generate_cached(model, torch.tensor([ids]), n, temperature=0)[0, len(ids):].tolist()


@pytest.mark.parametrize("block_tokens", [1, 4, 16, 128])
def test_parity_with_contiguous_cache(model, block_tokens):
    pool = BlockPool(model.cfg, 128 // block_tokens, block_tokens)
    seq = Sequence()
    assert generate_paged(model, PROMPT, 30, seq, pool) == alone(model, PROMPT, 30)
    assert seq.length == 21 + 29 and len(seq.table) == -(-50 // block_tokens)
    seq.release(pool)
    assert pool.in_use() == 0 and len(pool.free) == pool.blocks


def test_logits_match(model):
    from lab.kv import KVCache, forward_cached

    pool, seq = BlockPool(model.cfg, 16, 8), Sequence()
    cache = KVCache(model.cfg)
    ids = torch.tensor([PROMPT])
    assert torch.allclose(forward_paged(model, ids, seq, pool), forward_cached(model, ids, cache), atol=1e-5)
    step = torch.tensor([[5]])
    assert torch.allclose(forward_paged(model, step, seq, pool), forward_cached(model, step, cache), atol=1e-5)


def test_fork_with_copy_on_write_keeps_both(model):
    pool, seq = BlockPool(model.cfg, 32, 16), Sequence()
    forward_paged(model, torch.tensor([PROMPT]), seq, pool)  # 21 tokens: block 1 is partly full
    twin = pool.fork(seq)
    assert pool.refs[seq.table[0]] == 2 and pool.refs[seq.table[1]] == 2
    a = generate_paged(model, [3], 10, seq, pool)
    b = generate_paged(model, [9], 10, twin, pool)
    assert a == alone(model, PROMPT + [3], 10) and b == alone(model, PROMPT + [9], 10)
    assert seq.table[0] == twin.table[0] and seq.table[1] != twin.table[1]  # the full block stays shared
    seq.release(pool)
    twin.release(pool)
    assert pool.in_use() == 0


def test_writing_in_place_corrupts_the_first(model):
    pool, seq = BlockPool(model.cfg, 32, 16, copy_on_write=False), Sequence()
    forward_paged(model, torch.tensor([PROMPT]), seq, pool)
    twin = pool.fork(seq)
    forward_paged(model, torch.tensor([[3]]), seq, pool)  # position 21, row 5 of the shared block
    forward_paged(model, torch.tensor([[9]]), twin, pool)  # the same row, overwritten
    clean_pool, clean = BlockPool(model.cfg, 32, 16), Sequence()
    forward_paged(model, torch.tensor([PROMPT + [3]]), clean, clean_pool)
    step = torch.tensor([[5]])
    assert not torch.allclose(forward_paged(model, step, seq, pool), forward_paged(model, step, clean, clean_pool),
                              atol=1e-4)


def test_register_lookup_and_lru_eviction(model):
    pool = BlockPool(model.cfg, 4, 4)
    a = Sequence()
    forward_paged(model, torch.tensor([PROMPT[:8]]), a, pool)
    pool.register(a, ["h0", "h1"])
    b = pool.lookup(["h0", "h1", "h2"])
    assert b.table == a.table and b.length == 8 and pool.refs[a.table[0]] == 2
    a.release(pool)
    b.release(pool)
    assert pool.in_use() == 0 and list(pool.cached) == ["h0", "h1"] and len(pool.free) == 2
    c = Sequence()
    forward_paged(model, torch.tensor([PROMPT[:12]]), c, pool)  # three blocks: two free, then h0 evicted
    assert "h0" not in pool.cached and list(pool.cached) == ["h1"]
    assert pool.lookup(["h0"]).table == []


def test_pool_exhausted_raises(model):
    pool, seq = BlockPool(model.cfg, 2, 4), Sequence()
    with pytest.raises(MemoryError, match="no free KV block: all 2 are referenced"):
        forward_paged(model, torch.tensor([PROMPT[:9]]), seq, pool)
