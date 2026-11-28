"""s04's Algorithm 1 as one lab.gpusim kernel, T = 64, d = 16, tiles of 16: a single block of
16 x 16 threads runs both loops, as the first FlashAttention ran one block per head. Tiles of
K, V, Q and S live in shared memory; S and P never reach global memory. The bytes it asks of
global memory, against s07's model. Counted, never timed."""
import math

import numpy as np
from lab.gpusim import Device
from s07_traffic_model import flash_traffic
from s08_gpusim_standard import B, D, T


def flash_fa1(t, q, k, v, o, ell, m):
    ks, vs, qs = t.shared("ks", (B, D)), t.shared("vs", (B, D)), t.shared("qs", (B, D))
    ss, stat = t.shared("ss", (B, B)), t.shared("stat", (B, 2))
    r, c = t.threadIdx.y, t.threadIdx.x
    for j0 in range(0, T, B):
        ks[r, c] = k[j0 + r, c]                   # a tile of K and V, loaded once
        vs[r, c] = v[j0 + r, c]
        for i0 in range(0, T, B):
            qs[r, c] = q[i0 + r, c]               # every tile of Q, with O, ell and m
            o_old = o[i0 + r, c]
            if c == 0:
                stat[r, 0], stat[r, 1] = m[i0 + r], ell[i0 + r]
            yield t.syncthreads()
            ss[r, c] = sum(qs[r, x] * ks[c, x] for x in range(D)) / math.sqrt(D)
            yield t.syncthreads()
            m_t = max(ss[r, x] for x in range(B))
            ell_t = sum(math.exp(ss[r, x] - m_t) for x in range(B))
            pv = sum(math.exp(ss[r, x] - m_t) * vs[x, c] for x in range(B))
            m_old, ell_old = stat[r, 0], stat[r, 1]
            m_new = max(m_old, m_t)
            a, b = math.exp(m_old - m_new), math.exp(m_t - m_new)
            ell_new = a * ell_old + b * ell_t
            o[i0 + r, c] = (a * ell_old * o_old + b * pv) / ell_new
            yield t.syncthreads()
            if c == 0:
                m[i0 + r], ell[i0 + r] = m_new, ell_new


if __name__ == "__main__":
    g = np.random.default_rng(0)
    hq, hk, hv = (g.standard_normal((T, D)).astype(np.float32) for _ in range(3))
    dev = Device()
    q, k, v = (dev.array(x) for x in (hq, hk, hv))
    o, ell = dev.zeros((T, D), name="O"), dev.zeros(T, name="ell")
    m = dev.array(np.full(T, -np.inf, np.float32), name="m")
    c = dev.launch(flash_fa1, 1, (B, B), q, k, v, o, ell, m)
    sm = hq.astype(np.float64) @ hk.T / math.sqrt(D)
    ref = np.exp(sm - sm.max(1, keepdims=True))
    ref = ref / ref.sum(1, keepdims=True) @ hv
    print(f"max |difference| from numpy: {np.abs(dev.to_host(o) - ref).max():.1e}")
    print(f"{c.global_load_bytes} bytes loaded, {c.global_store_bytes} stored;"
          f" {c.global_bytes_requested // 4} elements")
    print(f"s07's model, tiles of 16: {flash_traffic(T, D, 4 * D * B)} elements")
    print(c.report(["blocks", "barriers", "races"]))
