"""FlashAttention's forward pass (Dao et al. 2022, Algorithm 1) in numpy. The outer loop takes a
tile of K and V; the inner loop takes every tile of Q with its rows of O and its statistics m
(running max) and ell (running sum), updates them, and writes them back. S and P exist only one
br x bc tile at a time. Checked against s01 computed in float64."""
import numpy as np
from s01_standard import attention


def flash(q, k, v, br, bc):
    T, d = q.shape
    o = np.zeros_like(q)
    ell = np.zeros(T, q.dtype)
    m = np.full(T, -np.inf, q.dtype)
    for j in range(0, T, bc):                          # a tile of K and V, loaded once
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, T, br):                      # every tile of Q, with its O, ell and m
            s = q[i:i + br] @ kj.T * d ** -0.5         # br x bc, on chip
            m_t = s.max(axis=1)
            p = np.exp(s - m_t[:, None])
            ell_t = p.sum(axis=1)
            m_new = np.maximum(m[i:i + br], m_t)
            a, b = np.exp(m[i:i + br] - m_new), np.exp(m_t - m_new)
            ell_new = a * ell[i:i + br] + b * ell_t
            o[i:i + br] = ((a * ell[i:i + br])[:, None] * o[i:i + br]
                           + b[:, None] * (p @ vj)) / ell_new[:, None]
            ell[i:i + br], m[i:i + br] = ell_new, m_new
    return o, m + np.log(ell)                            # O and each row's logsumexp


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v = (g.standard_normal((256, 32), dtype=np.float32) for _ in range(3))
    ref = attention(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64))
    for br, bc in ((32, 64), (16, 256), (256, 16), (1, 1)):
        o, _ = flash(q, k, v, br, bc)
        print(f"tiles {br:3d} x {bc:3d}: {o.dtype}, max |difference| from s01 in float64"
              f" {np.abs(o - ref).max():.1e}")
    print("s01 itself in float32:", f"{np.abs(attention(q, k, v) - ref).max():.1e}")
