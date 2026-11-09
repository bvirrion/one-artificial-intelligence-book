import os
import tempfile
import time

import numpy as np

SIZE, BLOCK, PAGE, READS = 200 * 2**20, 2**20, 4096, 2000  # 200 MiB; 1 MiB blocks; 2,000 random reads of 4 KiB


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


def read_random(path):
    """READS reads of 4 KiB at random aligned offsets; microseconds per read."""
    offsets = np.random.default_rng(1).integers(0, SIZE // PAGE, READS) * PAGE
    fd = os.open(path, os.O_RDONLY)
    start = time.perf_counter()
    for offset in offsets.tolist():
        os.pread(fd, PAGE, offset)
    elapsed = time.perf_counter() - start
    os.close(fd)
    return elapsed / READS * 1e6


with tempfile.TemporaryDirectory() as tmp:  # removed, with the file, when the block ends
    path = os.path.join(tmp, "data.bin")
    write(path)
    print("pattern                  cold (from the disk)   warm (page cache)")
    drop_cache(path)
    cold, warm = read_all(path), read_all(path)
    print(f"sequential, 1 MiB blocks  {cold:14.1f} GB/s   {warm:12.1f} GB/s")
    drop_cache(path)
    cold, warm = read_random(path), read_random(path)
    print(f"random, 4 KiB             {cold:14.1f} us     {warm:12.1f} us")
    print(f"random 4 KiB, as GB/s     {PAGE / cold / 1e3:14.3f} GB/s   {PAGE / warm / 1e3:12.3f} GB/s")
