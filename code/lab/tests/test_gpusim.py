"""lab.gpusim: oracles (results equal numpy, counts equal what the access pattern predicts) and mutants (a worse
pattern must count worse, a missing barrier must be caught)."""
import numpy as np
import pytest
from lab.gpusim import CC80, BarrierDivergence, Device, LaunchError, MemoryFault, coalescing, occupancy

N = 256


def gid(t):
    return t.blockIdx.x * t.blockDim.x + t.threadIdx.x


def add(t, x, y, z, n):
    i = gid(t)
    if i < n:
        z[i] = x[i] + y[i]


def strided_copy(t, x, y, stride):
    i = gid(t)
    y[i] = x[(i * stride) % x.size]


def offset_copy(t, x, y, k):
    i = gid(t)
    y[i] = x[i + k]


@pytest.fixture
def dev():
    return Device()


def test_vector_add_equals_numpy_and_counts_four_sectors_per_request(dev):
    a, b = np.arange(N, dtype=np.float32), np.ones(N, dtype=np.float32)
    x, y, z = dev.array(a), dev.array(b), dev.empty(N)
    c = dev.launch(add, 4, 64, x, y, z, N)
    assert np.array_equal(dev.to_host(z), a + b)
    assert (c.blocks, c.threads, c.warps) == (4, 256, 8)
    assert c.global_load_requests == 16 and c.global_load_sectors == 16 * 4
    assert c.global_store_requests == 8 and c.global_store_sectors == 8 * 4
    assert c.global_efficiency == 1.0 and c.races == 0
    assert dev.counters.h2d_bytes == 2 * N * 4 and dev.counters.d2h_bytes == N * 4


def test_bounds_check_guards_a_partial_last_block(dev):
    a = np.arange(100, dtype=np.float32)
    x, y, z = dev.array(a), dev.array(a), dev.zeros(100)
    dev.launch(add, 2, 64, x, y, z, 100)
    assert np.array_equal(dev.to_host(z), 2 * a)


def test_missing_bounds_check_is_a_memory_fault(dev):
    def unguarded(t, x, y):
        y[gid(t)] = x[gid(t)]

    x, y = dev.array(np.zeros(100, np.float32)), dev.empty(100)
    with pytest.raises(MemoryFault, match=r"thread 36 of block 1: a\d+\[100\] is out of bounds"):
        dev.launch(unguarded, 2, 64, x, y)


def test_negative_index_is_out_of_bounds_not_wrapped(dev):
    def back(t, x, y):
        y[0] = x[t.threadIdx.x - 1]

    with pytest.raises(MemoryFault):
        dev.launch(back, 1, 32, dev.zeros(32), dev.zeros(1))


def test_host_access_is_a_fault(dev):
    x = dev.zeros(4)
    with pytest.raises(MemoryFault, match="to_host"):
        x[0]


@pytest.mark.parametrize("stride, sectors", [(1, 4), (2, 8), (4, 16), (8, 32), (32, 32)])
def test_strided_loads_move_more_sectors(dev, stride, sectors):
    x, y = dev.array(np.arange(32 * 64, dtype=np.float32)), dev.empty(32)
    c = dev.launch(strided_copy, 1, 32, x, y, stride)
    assert c.global_load_sectors == sectors
    assert np.array_equal(dev.to_host(y), np.arange(32, dtype=np.float32) * stride)


def test_misaligned_copy_costs_one_extra_sector_per_request(dev):
    x, y = dev.array(np.arange(N + 1, dtype=np.float32)), dev.empty(N)
    aligned = dev.launch(offset_copy, 4, 64, x, y, 0)
    shifted = dev.launch(offset_copy, 4, 64, x, y, 1)
    assert shifted.global_load_sectors - aligned.global_load_sectors == aligned.global_load_requests


def test_coalescing_helper():
    assert coalescing([4 * i for i in range(32)]) == {"sectors": 4, "bytes_requested": 128, "bytes_moved": 128,
                                                      "efficiency": 1.0}
    assert coalescing([128 * i for i in range(32)])["sectors"] == 32


def test_divergent_branch_lowers_simt_efficiency(dev):
    def uniform(t, y):
        y[t.threadIdx.x] = 1.0

    def parity(t, y):
        if t.lane % 2 == 0:
            y[t.threadIdx.x] = 1.0
        else:
            y[t.threadIdx.x] = 2.0

    y = dev.zeros(64)
    assert dev.launch(uniform, 1, 64, y).simt_efficiency == 1.0
    c = dev.launch(parity, 1, 64, y)
    assert c.simt_efficiency < 1.0
    assert c.thread_instructions == 64 * 2  # the if, then one assignment
    assert c.warp_instructions == 2 * 3  # each warp issues the if and both assignments
    assert list(dev.to_host(y)[:4]) == [1.0, 2.0, 1.0, 2.0]


def transpose(t, x, y, pad):
    tile = t.shared("tile", (32, 32 + pad))
    tx, ty = t.threadIdx.x, t.threadIdx.y
    tile[ty, tx] = x[ty * 32 + tx]
    yield t.syncthreads()
    y[ty * 32 + tx] = tile[tx, ty]


def test_column_reads_of_a_tile_conflict_and_padding_removes_it(dev):
    a = np.arange(1024, dtype=np.float32)
    x, y = dev.array(a), dev.empty(1024)
    plain = dev.launch(transpose, 1, (32, 32), x, y, 0)
    assert np.array_equal(dev.to_host(y).reshape(32, 32), a.reshape(32, 32).T)
    assert plain.bank_conflicts == 32 * 31 and plain.barriers == 1
    padded = dev.launch(transpose, 1, (32, 32), x, y, 1)
    assert padded.bank_conflicts == 0 and padded.shared_wavefronts == 64
    assert np.array_equal(dev.to_host(y).reshape(32, 32), a.reshape(32, 32).T)


def test_one_word_read_by_every_lane_is_a_broadcast(dev):
    def bcast(t, y):
        s = t.shared("s", 32)
        s[t.lane] = t.lane
        yield t.syncthreads()
        y[t.lane] = s[0]

    c = dev.launch(bcast, 1, 32, dev.zeros(32))
    assert c.bank_conflicts == 0 and c.shared_wavefronts == 2


def tree_sum(t, x, out, sync):
    s = t.shared("s", 64)
    i = t.threadIdx.x
    s[i] = x[i]
    if sync:
        yield t.syncthreads()
    stride = 32
    while stride > 0:
        if i < stride:
            s[i] = s[i] + s[i + stride]
        if sync:
            yield t.syncthreads()
        stride //= 2
    if i == 0:
        out[0] = s[0]


def test_reduction_with_barriers_is_exact_under_every_schedule(dev):
    x, out = dev.array(np.arange(64, dtype=np.float32)), dev.zeros(1)
    for schedule in ("ordered", "reversed", 1, 2, 3):
        c = dev.launch(tree_sum, 1, 64, x, out, True, schedule=schedule)
        assert dev.to_host(out)[0] == 2016.0 and c.races == 0 and c.barriers == 7


def test_reduction_without_barriers_races_and_depends_on_the_schedule(dev):
    x, out = dev.array(np.arange(64, dtype=np.float32)), dev.zeros(1)
    results = set()
    for schedule in ("ordered", "reversed", 1, 2, 3):
        c = dev.launch(tree_sum, 1, 64, x, out, False, schedule=schedule)
        assert c.races > 0 and "no barrier between" in c.race_examples[0]
        results.add(str(dev.to_host(out)[0]))
    assert len(results) > 1


def test_barrier_in_a_divergent_branch(dev):
    def half(t):
        if t.threadIdx.x < 32:
            yield t.syncthreads()

    with pytest.raises(BarrierDivergence, match="threads 32-63 exited; threads 0-31 wait"):
        dev.launch(half, 1, 64)


def test_two_different_barriers(dev):
    def two(t):
        if t.threadIdx.x < 32:
            yield t.syncthreads()
        else:
            yield t.syncthreads()

    with pytest.raises(BarrierDivergence):
        dev.launch(two, 1, 64)


def test_shuffle_down_sums_each_warp(dev):
    def warp_sum(t, x, out):
        v = x[t.threadIdx.x]
        d = 16
        while d > 0:
            v = v + (yield t.shfl_down(v, d))
            d //= 2
        if t.lane == 0:
            out[t.warp] = v

    x, out = dev.array(np.arange(64, dtype=np.float32)), dev.zeros(2)
    c = dev.launch(warp_sum, 1, 64, x, out)
    assert list(dev.to_host(out)) == [496.0, 1520.0]
    assert c.shuffles == 2 * 5 and c.shared_load_requests == 0 and c.races == 0


def test_shuffle_xor_gives_every_lane_the_total(dev):
    def butterfly(t, x, y):
        v = x[t.lane]
        m = 16
        while m > 0:
            v = v + (yield t.shfl_xor(v, m))
            m //= 2
        y[t.lane] = v

    x, y = dev.array(np.arange(32, dtype=np.float32)), dev.zeros(32)
    dev.launch(butterfly, 1, 32, x, y)
    assert np.all(dev.to_host(y) == 496.0)


def test_partial_warp_and_out_of_range_shuffle_keeps_own_value(dev):
    def down(t, y):
        y[t.threadIdx.x] = yield t.shfl_down(t.threadIdx.x, 4)

    y = dev.zeros(40)
    c = dev.launch(down, 1, 40, y)
    assert c.warps == 2
    got = dev.to_host(y)
    assert got[0] == 4 and got[31] == 31 and got[32] == 36 and got[39] == 39


def test_atomics_do_not_race_and_plain_increments_do(dev):
    keys = np.random.default_rng(0).integers(0, 8, size=N)

    def hist_atomic(t, k, h):
        t.atomic_add(h, int(k[gid(t)]), 1)

    def hist_plain(t, k, h):
        j = int(k[gid(t)])
        h[j] = h[j] + 1

    k = dev.array(keys)
    h = dev.zeros(8, dtype=np.int64)
    c = dev.launch(hist_atomic, 4, 64, k, h)
    assert np.array_equal(dev.to_host(h), np.bincount(keys, minlength=8)) and c.races == 0 and c.atomics == N
    assert dev.launch(hist_plain, 4, 64, k, dev.zeros(8, dtype=np.int64)).races > 0


def test_syncwarp_orders_lanes_of_one_warp(dev):
    def neighbour(t, y, sync):
        s = t.shared("s", 32)
        s[t.lane] = t.lane
        if sync:
            yield t.syncwarp()
        y[t.lane] = s[(t.lane + 1) % 32]

    y = dev.zeros(32)
    assert dev.launch(neighbour, 1, 32, y, True).races == 0
    assert dev.launch(neighbour, 1, 32, y, False).races > 0


def test_own_write_then_read_is_not_a_race(dev):
    def own(t, y):
        y[t.lane] = 1.0
        y[t.lane] = y[t.lane] + 1.0

    assert dev.launch(own, 1, 32, dev.zeros(32)).races == 0


def test_two_dimensional_grid(dev):
    def mat_add(t, a, b, c, rows, cols):
        r = t.blockIdx.y * t.blockDim.y + t.threadIdx.y
        q = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
        if r < rows and q < cols:
            c[r, q] = a[r, q] + b[r, q]

    A = np.arange(20 * 37, dtype=np.float32).reshape(20, 37)
    a, b, c = dev.array(A), dev.array(A), dev.empty((20, 37))
    dev.launch(mat_add, (3, 3), (16, 8), a, b, c, 20, 37)
    assert np.array_equal(dev.to_host(c), 2 * A)


def test_fresh_memory_is_poisoned(dev):
    assert np.isnan(dev.to_host(dev.empty(3))).all()
    assert (dev.to_host(dev.empty(3, dtype=np.int32)) == np.iinfo(np.int32).min).all()


def test_launch_limits(dev):
    with pytest.raises(LaunchError):
        dev.launch(add, 1, 1025, dev.zeros(1), dev.zeros(1), dev.zeros(1), 0)

    def big(t):
        t.shared("s", 13 * 1024)  # 52 KiB of float32

    with pytest.raises(LaunchError, match="too much shared memory"):
        dev.launch(big, 1, 32)


def test_counters_add_up(dev):
    x, y = dev.array(np.arange(64, dtype=np.float32)), dev.empty(64)
    c1 = dev.launch(strided_copy, 1, 64, x, y, 1)
    c2 = dev.launch(strided_copy, 1, 64, x, y, 2)
    s = c1 + c2
    assert s.launches == 2 and s.global_load_sectors == c1.global_load_sectors + c2.global_load_sectors
    assert "global_load_sectors" in s.report()


def test_occupancy_against_hand_arithmetic():
    assert occupancy(CC80, 256, 32, 0)["warps_per_sm"] == 64
    o = occupancy(CC80, 256, 64, 0)
    assert o["warps_per_sm"] == 32 and o["limiter"] == "registers"
    o = occupancy(CC80, 128, 32, 48 * 1024)  # 48 KiB + 1 KiB reserved: three blocks in 164 KiB
    assert o["blocks_per_sm"] == 3 and o["limiter"] == "shared"
    assert occupancy(CC80, 32, 16, 0)["limiter"] == "blocks"  # 32 blocks of one warp: half the warps
    with pytest.raises(LaunchError):
        occupancy(CC80, 256, 256, 0)
