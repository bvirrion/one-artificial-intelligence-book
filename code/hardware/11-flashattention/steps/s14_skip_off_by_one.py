"""s13 with the skip test written with the tile's first query instead of its last: a tile is
skipped as soon as its first key comes after the first query of the Q tile. Square tiles
and tall tiles tried; the rows that go wrong, counted."""
import numpy as np


def flash_causal(q, k, v, br, bc):
    T, d = q.shape
    o, ell, m = np.zeros_like(q), np.zeros(T, q.dtype), np.full(T, -np.inf, q.dtype)
    counts = {"computed": 0, "masked": 0, "skipped": 0}
    for j in range(0, T, bc):
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, T, br):
            if j > i:                                  # first key after the FIRST query
                counts["skipped"] += 1
                continue
            s = q[i:i + br] @ kj.T * d ** -0.5
            if j + bc - 1 > i:                         # last key after the first query
                rows, cols = np.arange(i, i + br)[:, None], np.arange(j, j + bc)[None, :]
                s = np.where(cols > rows, -np.inf, s)
                counts["masked"] += 1
            else:
                counts["computed"] += 1
            m_new = np.maximum(m[i:i + br], s.max(axis=1))
            p, a = np.exp(s - m_new[:, None]), np.exp(m[i:i + br] - m_new)
            ell_new = a * ell[i:i + br] + p.sum(axis=1)
            o[i:i + br] = ((a * ell[i:i + br])[:, None] * o[i:i + br]
                           + p @ vj) / ell_new[:, None]
            ell[i:i + br], m[i:i + br] = ell_new, m_new
    return o, counts


def causal_reference(q, k, v):
    s = q @ k.T * q.shape[1] ** -0.5
    s = np.where(np.triu(np.ones(s.shape, bool), 1), -np.inf, s)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True) @ v


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v = (g.standard_normal((256, 32)) for _ in range(3))
    ref = causal_reference(q, k, v)
    for br, bc in ((32, 32), (32, 16)):
        o, _ = flash_causal(q, k, v, br, bc)
        wrong = np.flatnonzero(np.abs(o - ref).max(axis=1) > 1e-9)
        print(f"tiles {br} x {bc}: {len(wrong):3d} rows wrong, max |difference|"
              f" {np.abs(o - ref).max():.1e}; first wrong rows {wrong[:4].tolist()}")
