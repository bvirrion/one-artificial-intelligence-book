"""Transpose a 64 x 64 matrix two ways: one element a thread (reads along rows, writes down
columns), or a 32 x 32 tile staged in shared memory, so that reads and writes go along rows."""
import numpy as np
from lab.gpusim import Device

N, TILE = 64, 32
dev = Device()
host = np.arange(N * N, dtype=np.float32).reshape(N, N)
a = dev.array(host)


def naive(t, a, out):
    row = t.blockIdx.y * TILE + t.threadIdx.y
    col = t.blockIdx.x * TILE + t.threadIdx.x
    out[col, row] = a[row, col]          # neighbouring threads write 64 floats apart


def tiled(t, a, out):
    tile = t.shared("tile", (TILE, TILE))
    tx, ty = t.threadIdx.x, t.threadIdx.y
    tile[ty, tx] = a[t.blockIdx.y * TILE + ty, t.blockIdx.x * TILE + tx]    # read along a row
    yield t.syncthreads()                                                   # the tile is full
    out[t.blockIdx.x * TILE + ty, t.blockIdx.y * TILE + tx] = tile[tx, ty]  # write along a row


for kernel in (naive, tiled):
    out = dev.empty((N, N))
    c = dev.launch(kernel, (2, 2), (TILE, TILE), a, out)
    ok = np.array_equal(dev.to_host(out), host.T)
    print(f"{kernel.__name__:6s} correct {ok}: load sectors {c.global_load_sectors:4d}, "
          f"store sectors {c.global_store_sectors:4d}, bank conflicts {c.bank_conflicts:4d}")
