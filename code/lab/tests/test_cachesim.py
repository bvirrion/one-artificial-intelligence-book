"""lab.cachesim: set mapping, LRU, the hierarchy's fills and write-backs, the run-collapsing shortcut, the prefetcher,
and the two loop orders of Book 7 ch. 2 counted on small arrays."""
import numpy as np
import pytest
from lab.cachesim import LAPTOP, Cache, Hierarchy, laptop


def one(size=256, ways=2, line=64, **kw):
    return Hierarchy([Cache(size, line, ways, "L1", **kw)])


def test_geometry():
    c = Cache(48 * 1024, 64, 12, "L1")
    assert c.sets == 64 and "48 KiB, 12-way, 64 sets" in repr(c)
    with pytest.raises(ValueError):
        Cache(1000, 64, 4)
    with pytest.raises(ValueError):
        Hierarchy([Cache(256, 64, 2), Cache(512, 32, 2)])


def test_same_line_hits_and_lru_eviction():
    h = one()                                     # 2 sets x 2 ways of 64 bytes
    c = h.run([0, 4, 60])                         # one line: one miss, two hits
    assert (c["L1"].misses, c["L1"].hits) == (1, 2)
    h.reset()
    # lines 0, 2, 4 all map to set 0; with two ways the third evicts the least recently used
    c = h.run([0, 128, 0, 256, 128])
    assert c["L1"].misses == 4 and c["L1"].hits == 1   # 0 m, 128 m, 0 h, 256 m (evicts 128), 128 m


def test_conflict_misses_against_a_fully_associative_cache():
    addrs = [0, 128, 256] * 10                    # three lines in one set of a 2-way cache
    assert one().run(addrs)["L1"].misses == 30
    assert one(ways=4).run(addrs)["L1"].misses == 3     # 256 bytes, 4-way: one set holds all three


def test_hierarchy_fills_inner_levels():
    h = Hierarchy([Cache(128, 64, 2, "L1"), Cache(1024, 64, 4, "L2")])
    h.run([0, 64, 128])                           # L1 holds 2 lines: line 0 is evicted from L1, kept in L2
    c = h.run([0])
    assert c["L1"].misses == 4 and c["L2"].hits == 1 and c.memory_reads == 3


def test_write_back_counts_dirty_lines_once():
    h = one(size=128, ways=2)                     # one set, two ways
    h.run([0, 64], writes=[True, False])
    c = h.run([128, 192])                         # evicts both: only line 0 was dirty
    assert c["L1"].writebacks == 1 and c.memory_writes == 1 and c.memory_reads == 4
    assert c.memory_bytes == 5 * 64


def test_collapsed_runs_match_access_by_access():
    rng = np.random.default_rng(0)
    addrs = np.repeat(rng.integers(0, 1 << 16, 300) * 4, rng.integers(1, 5, 300))
    fast = laptop(2).run(addrs)
    slow = laptop(2)
    for a in addrs:
        slow.access_line(int(a) // 64)
    ref = slow.counts()
    # the collapsed run counts the repeats as L1 hits; access_line counts them as lookups that hit
    assert fast["L1"].misses == ref["L1"].misses and fast["L2"].misses == ref["L2"].misses
    assert fast.accesses == ref.accesses == len(addrs) and fast["L1"].accesses == ref["L1"].accesses


def test_next_line_prefetch_hides_a_sequential_stream():
    addrs = np.arange(0, 64 * 1000, 4)
    plain, pref = one(4096, 4).run(addrs), one(4096, 4, prefetch_next=True).run(addrs)
    assert plain["L1"].misses == 1000
    assert pref["L1"].misses == 500 and pref["L1"].prefetches == 500 and pref.memory_reads == 1000


def test_row_and_column_order():
    n = 256                                       # a 256 x 256 float32 matrix: 256 KiB, larger than L1
    rows = (np.arange(n)[:, None] * n + np.arange(n)[None, :]).ravel() * 4
    cols = (np.arange(n)[None, :] * n + np.arange(n)[:, None]).ravel() * 4
    r, c = laptop(1).run(rows), laptop(1).run(cols)
    assert r["L1"].misses == n * n // 16          # one miss per 64-byte line of 16 floats
    assert c["L1"].misses == n * n                # every access a new line: a column's 256 lines evict each other
    assert laptop(2).run(cols)["L2"].misses == n * n // 16   # 256 KiB fits in L2: each line read once


def test_laptop_shape():
    h = laptop()
    assert [c.name for c in h.caches] == ["L1", "L2", "L3"] and [c.sets for c in h.caches] == [64, 2048, 32768]
    assert LAPTOP[0] == ("L1", 49152, 12)
