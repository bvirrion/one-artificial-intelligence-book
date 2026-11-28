import numpy as np


def paged_decode(q, pool, seq):
    """Attention of one query q (d,) over the cached keys and values of sequence
    seq in a PagedKV pool, block by block, with no gathered copy: an online
    softmax keeps a running maximum m, a running sum and an unnormalised output."""
    d, n, size = len(q), pool.lengths[seq], pool.block
    m, total, acc = -np.inf, 0.0, np.zeros(pool.v.shape[-1])
    for j, b in enumerate(pool.tables[seq]):
        used = min(size, n - j * size)  # the last block may be partly filled
        k, v = pool.k[b, :used], pool.v[b, :used]
        s = k @ q / np.sqrt(d)
        m_new = max(m, s.max())
        scale = np.exp(m - m_new)  # rescale what was summed under the old maximum
        p = np.exp(s - m_new)
        total = total * scale + p.sum()
        acc = acc * scale + p @ v
        m = m_new
    return acc / total
