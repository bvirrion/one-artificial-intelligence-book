import json
from pathlib import Path

import numpy as np


def pieces(shards, start, stop, itemsize):
    """(file, byte offset, byte count) reads covering elements [start, stop)."""
    out = []
    for e in sorted(shards, key=lambda e: e["offset"]):
        lo = max(start, e["offset"])
        hi = min(stop, e["offset"] + e["length"])
        if lo < hi:
            out.append((e["file"], (lo - e["offset"]) * itemsize, (hi - lo) * itemsize))
    return out


def load_chunk(directory, rank, world, open_=open):
    """Rank's chunk, as np.array_split cuts the tensor for the new world size,
    reading only the bytes of that chunk from whichever old shards hold them."""
    d = Path(directory)
    m = json.loads((d / "manifest.json").read_text())
    q, r = divmod(m["numel"], world)
    start = rank * q + min(rank, r)
    stop = start + q + (rank < r)
    parts = []
    for name, offset, count in pieces(m["shards"], start, stop, m["itemsize"]):
        with open_(d / name, "rb") as f:
            f.seek(offset)
            parts.append(f.read(count))
    return np.frombuffer(b"".join(parts), dtype=m["dtype"])
