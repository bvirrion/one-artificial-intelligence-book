"""s04 with one factor missing: the rows of O computed so far are not rescaled by
exp(m_old - m_new) when a tile raises the running max. Tried with the scores scaled down,
where the max barely moves between tiles, and at full size."""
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
            o[i:i + br] = (ell[i:i + br][:, None] * o[i:i + br]       # no factor a
                           + b[:, None] * (p @ vj)) / ell_new[:, None]
            ell[i:i + br], m[i:i + br] = ell_new, m_new
    return o, m + np.log(ell)                            # O and each row's logsumexp


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v = (g.standard_normal((256, 32), dtype=np.float32) for _ in range(3))
    for scale in (0.01, 0.1, 1.0):
        o, ref = flash(q * scale, k, v, 32, 64)[0], attention(q * scale, k, v)
        print(f"scores x {scale:4.2f}: max |difference| {np.abs(o - ref).max():.1e}")
