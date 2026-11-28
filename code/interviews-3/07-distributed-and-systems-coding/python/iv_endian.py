import struct

import numpy as np


def write_le(path, values):
    """A u32 count, then float32 values, both little-endian on any host."""
    a = np.asarray(values, dtype="<f4")  # '<' fixes the byte order, '=' would not
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(a)))
        f.write(a.tobytes())


def read_le(path):
    data = open(path, "rb").read()
    (n,) = struct.unpack_from("<I", data, 0)
    return np.frombuffer(data, dtype="<f4", count=n, offset=4)


def read_be_floats(data):
    """float32 values stored big-endian, returned in the host's own order."""
    return np.frombuffer(data, dtype=">f4").astype(np.float32)
