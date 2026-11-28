import json
import math
import mmap
import struct

import numpy as np


def save(path, tensors):
    """Header length (u64), a JSON header padded to 8 bytes, then the raw bytes."""
    arrays = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    head, pos = {}, 0
    for name, a in arrays.items():
        head[name] = dict(dtype=a.dtype.str, shape=a.shape, span=[pos, pos + a.nbytes])
        pos += a.nbytes
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)  # the data start 8-byte aligned
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        f.writelines(a.tobytes() for a in arrays.values())


def load(path):
    """Read-only arrays over a map of the file; ValueError on a bad header."""
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    (n,) = struct.unpack_from("<Q", m, 0)
    if 8 + n > len(m):
        raise ValueError("header runs past the end")
    out, spans, base = {}, [], 8 + n
    for name, e in json.loads(m[8:base]).items():
        dt, (lo, hi), count = np.dtype(e["dtype"]), e["span"], math.prod(e["shape"])
        if not 0 <= lo <= hi <= len(m) - base or hi - lo != count * dt.itemsize:
            raise ValueError(f"bad span for {name}")
        spans.append((lo, hi))
        out[name] = np.frombuffer(m, dt, count, base + lo).reshape(e["shape"])
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
        raise ValueError("overlapping spans")
    return out
