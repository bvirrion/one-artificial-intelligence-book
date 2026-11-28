"""FlashAttention-2's loop order on lab.gpusim, T = 64, d = 16, tiles of 16: one block per tile
of Q, four blocks that never talk to each other; each loads its Q tile once, keeps O unscaled
in registers and divides by ell once at the end, then writes O and the logsumexp L once. K and
V are read by every block. Counted against s09's single block, never timed."""
import math

import numpy as np
from lab.gpusim import Device
from s08_gpusim_standard import B, D, T
from s09_gpusim_flash import flash_fa1


def flash_fa2(t, q, k, v, o, lse):
    ks, vs, qs = t.shared("ks", (B, D)), t.shared("vs", (B, D)), t.shared("qs", (B, D))
    ss = t.shared("ss", (B, B))
    r, c = t.threadIdx.y, t.threadIdx.x
    i0 = t.blockIdx.x * B
    qs[r, c] = q[i0 + r, c]                       # this block's Q tile, loaded once
    acc, m, ell = 0.0, -math.inf, 0.0               # in registers, for the whole loop
    for j0 in range(0, T, B):
        ks[r, c] = k[j0 + r, c]
        vs[r, c] = v[j0 + r, c]
        yield t.syncthreads()
        ss[r, c] = sum(qs[r, x] * ks[c, x] for x in range(D)) / math.sqrt(D)
        yield t.syncthreads()
        m_new = max(m, max(ss[r, x] for x in range(B)))
        a = math.exp(m - m_new)
        ell = a * ell + sum(math.exp(ss[r, x] - m_new) for x in range(B))
        acc = a * acc + sum(math.exp(ss[r, x] - m_new) * vs[x, c] for x in range(B))
        m = m_new
        yield t.syncthreads()
    o[i0 + r, c] = acc / ell                        # scaled once, written once
    if c == 0:
        lse[i0 + r] = m + math.log(ell)


if __name__ == "__main__":
    g = np.random.default_rng(0)
    hq, hk, hv = (g.standard_normal((T, D)).astype(np.float32) for _ in range(3))
    sm = hq.astype(np.float64) @ hk.T / math.sqrt(D)
    ref = np.exp(sm - sm.max(1, keepdims=True))
    ref = ref / ref.sum(1, keepdims=True) @ hv
    dev = Device()
    q, k, v = (dev.array(x) for x in (hq, hk, hv))
    o1, l1 = dev.zeros((T, D)), dev.zeros(T)
    m1 = dev.array(np.full(T, -np.inf, np.float32))
    c1 = dev.launch(flash_fa1, 1, (B, B), q, k, v, o1, l1, m1)
    o2, lse = dev.zeros((T, D)), dev.zeros(T)
    c2 = dev.launch(flash_fa2, T // B, (B, B), q, k, v, o2, lse)
    print(f"max |difference| from numpy: {np.abs(dev.to_host(o2) - ref).max():.1e}")
    for name, c in (("s09, Algorithm 1", c1), ("FlashAttention-2", c2)):
        print(f"{name}: {c.blocks} blocks, {c.global_bytes_requested // 4:5d} elements moved,"
              f" {c.warp_instructions:6d} warp instructions, {c.barriers} barriers")
