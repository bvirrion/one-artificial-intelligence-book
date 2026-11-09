import os
import tempfile
import time

import numpy as np

SIZE, BLOCK = 200 * 2**20, 2**20  # 200 MiB of random bytes, read 1 MiB at a time


def write(path):
    """Write the file and wait until the disk has it."""
    data = np.random.default_rng(0).integers(0, 256, SIZE, dtype=np.uint8).tobytes()
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def drop_cache(path):
    """Ask the kernel to drop the file's pages from memory; it needs no privilege, and the next read goes to disk."""
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def read_all(path):
    """Read the whole file in blocks; GB per second."""
    start = time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        while f.read(BLOCK):
            pass
    return SIZE / (time.perf_counter() - start) / 1e9


with tempfile.TemporaryDirectory() as tmp:  # removed, with the file, when the block ends
    path = os.path.join(tmp, "data.bin")
    write(path)
    just_written = read_all(path)
    drop_cache(path)
    cold = read_all(path)
    warm = read_all(path)
    print(f"read right after writing: {just_written:5.1f} GB/s")
    print(f"read after dropping it  : {cold:5.1f} GB/s  (from the disk)")
    print(f"read again              : {warm:5.1f} GB/s  (from the page cache)")
