"""Standard attention as three lab.gpusim kernels, T = 64, d = 16: scores (a 16 x 16 tile of S
a block, Q and K tiles staged in shared memory), softmax (a block a row) and P V (a 16 x 16
tile of O a block). The simulator has no cache, so its byte counts are what the kernels ask
of global memory. Counted, never timed."""
import math

import numpy as np
from lab.gpusim import Device

T, D, B = 64, 16, 16


def scores(t, q, k, s):
    qs, ks = t.shared("qs", (B, D)), t.shared("ks", (B, D))
    r, c = t.threadIdx.y, t.threadIdx.x
    i0, j0 = t.blockIdx.y * B, t.blockIdx.x * B
    qs[r, c] = q[i0 + r, c]                       # each thread stages one element of each tile
    ks[r, c] = k[j0 + r, c]
    yield t.syncthreads()
    acc = 0.0
    for x in range(D):
        acc += qs[r, x] * ks[c, x]
    s[i0 + r, j0 + c] = acc / math.sqrt(D)


def softmax(t, s, p):
    row = t.shared("row", T)
    i, c = t.blockIdx.x, t.threadIdx.x
    row[c] = s[i, c]
    yield t.syncthreads()
    m = max(row[x] for x in range(T))
    total = sum(math.exp(row[x] - m) for x in range(T))
    p[i, c] = math.exp(row[c] - m) / total


def pv(t, p, v, o):
    ps, vs = t.shared("ps", (B, B)), t.shared("vs", (B, D))
    r, c = t.threadIdx.y, t.threadIdx.x
    i0 = t.blockIdx.x * B
    acc = 0.0
    for j0 in range(0, T, B):
        ps[r, c] = p[i0 + r, j0 + c]
        vs[r, c] = v[j0 + r, c]
        yield t.syncthreads()
        for x in range(B):
            acc += ps[r, x] * vs[x, c]
        yield t.syncthreads()
    o[i0 + r, c] = acc


def run(dev, q, k, v):
    s, p = dev.empty((T, T), name="S"), dev.empty((T, T), name="P")
    o = dev.empty((T, D), name="O")
    counts = [dev.launch(scores, (T // B, T // B), (B, B), q, k, s),
              dev.launch(softmax, T, T, s, p),
              dev.launch(pv, T // B, (B, B), p, v, o)]
    return dev.to_host(o), counts


if __name__ == "__main__":
    g = np.random.default_rng(0)
    hq, hk, hv = (g.standard_normal((T, D)).astype(np.float32) for _ in range(3))
    dev = Device()
    o, counts = run(dev, *(dev.array(x) for x in (hq, hk, hv)))
    sm = hq.astype(np.float64) @ hk.T / math.sqrt(D)
    ref = np.exp(sm - sm.max(1, keepdims=True))
    ref = ref / ref.sum(1, keepdims=True) @ hv
    print(f"max |difference| from numpy: {np.abs(o - ref).max():.1e}")
    for name, c in zip(("scores", "softmax", "P V"), counts, strict=True):
        print(f"{name:8s}: {c.global_load_bytes:6d} bytes loaded,"
              f" {c.global_store_bytes:6d} stored")
    total = sum(c.global_bytes_requested for c in counts)
    moved = sum(c.global_bytes_moved for c in counts)
    print(f"total   : {total} bytes, {total // 4} elements; moved {moved}")
