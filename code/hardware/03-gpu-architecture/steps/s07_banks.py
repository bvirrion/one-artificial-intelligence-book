"""The tiled transpose of s06, with tile rows of 32 floats and then 33: reading a column of the
tile, a warp's 32 threads hit one bank, or 32 different ones."""
import numpy as np
from lab.gpusim import Device

N, TILE = 64, 32
dev = Device()
host = np.arange(N * N, dtype=np.float32).reshape(N, N)
a = dev.array(host)


def tiled(t, a, out, width):
    tile = t.shared("tile", (TILE, width))     # width 33: one float of padding a row
    tx, ty = t.threadIdx.x, t.threadIdx.y
    tile[ty, tx] = a[t.blockIdx.y * TILE + ty, t.blockIdx.x * TILE + tx]    # read along a row
    yield t.syncthreads()                                                   # the tile is full
    out[t.blockIdx.x * TILE + ty, t.blockIdx.y * TILE + tx] = tile[tx, ty]  # write along a row


for width in (TILE, TILE + 1):
    out = dev.empty((N, N))
    c = dev.launch(tiled, (2, 2), (TILE, TILE), a, out, width)
    ok = np.array_equal(dev.to_host(out), host.T)
    print(f"tile rows of {width}, correct {ok}: shared load requests {c.shared_load_requests}, "
          f"wavefronts {c.shared_wavefronts:4d}, bank conflicts {c.bank_conflicts:4d}")
