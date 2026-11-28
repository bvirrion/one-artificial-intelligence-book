"""s04 with the running max starting at 0 instead of -inf. In exact arithmetic the result is the
same: m only has to be an upper bound that the rescale keeps consistent. In float32, when every
score of a row is far below 0, exp(s - 0) underflows to 0 for the whole row."""
import numpy as np
from s01_standard import attention
from s04_tiled import flash


def flash_m0(q, k, v, br, bc):
    T, d = q.shape
    o, ell, m = np.zeros_like(q), np.zeros(T, q.dtype), np.zeros(T, q.dtype)   # m from 0
    for j in range(0, T, bc):
        kj, vj = k[j:j + bc], v[j:j + bc]
        for i in range(0, T, br):
            s = q[i:i + br] @ kj.T * d ** -0.5
            m_new = np.maximum(m[i:i + br], s.max(axis=1))
            p = np.exp(s - m_new[:, None])
            a = np.exp(m[i:i + br] - m_new)
            ell_new = a * ell[i:i + br] + p.sum(axis=1)
            with np.errstate(invalid="ignore"):
                o[i:i + br] = ((a * ell[i:i + br])[:, None] * o[i:i + br]
                               + p @ vj) / ell_new[:, None]
            ell[i:i + br], m[i:i + br] = ell_new, m_new
    with np.errstate(divide="ignore"):
        return o, m + np.log(ell)                      # log 0 where a row underflowed


if __name__ == "__main__":
    g = np.random.default_rng(0)
    q, k, v = (g.standard_normal((64, 32), dtype=np.float32) for _ in range(3))
    q[:, 0] = 8.0                                   # with k[:, 0], shifts every score at once
    for shift in (0, 80, 95, 120):
        k[:, 0] = -shift * 32 ** 0.5 / 8
        ref = attention(*(x.astype(np.float64) for x in (q, k, v)))
        top = (q @ k.T * 32 ** -0.5).max(axis=1).mean()
        for name, fn in (("m from -inf", flash), ("m from 0   ", flash_m0)):
            o, _ = fn(q, k, v, 16, 16)
            bad = np.isnan(o).any(axis=1).sum()
            diff = np.nan if bad == len(o) else np.nanmax(np.abs(o - ref))
            print(f"row max about {top:6.1f}, {name}: {bad:2d} rows nan,"
                  f" max |difference| {diff:.1e}")
