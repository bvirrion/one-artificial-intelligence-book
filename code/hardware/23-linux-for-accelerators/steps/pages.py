"""Anonymous memory with or without huge pages, the kernel's count of them, random reads.

buffer() maps nbytes plus 2 MiB, so that a 2 MiB-aligned run of nbytes fits inside, advises the
kernel on that run before anything touches it (huge=None: no advice), and returns the run as
float32 values, filled."""
import mmap
import re

import numpy as np

HUGE = 2 * 2**20


def buffer(nbytes, huge, fill=True):
    m = mmap.mmap(-1, nbytes + HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)  # not shared
    start = -np.frombuffer(m, np.uint8).ctypes.data % HUGE   # first 2 MiB boundary
    if huge is not None:
        m.madvise(mmap.MADV_HUGEPAGE if huge else mmap.MADV_NOHUGEPAGE, start, nbytes)
    x = np.frombuffer(m, np.float32, count=nbytes // 4, offset=start)
    if fill:
        x[:] = 1.0                                    # the first touch: pages are made here
    return x


def huge_mib(x):
    """MiB of x's mapping that the kernel backs with huge pages, read from /proc/self/smaps."""
    inside = False
    for line in open("/proc/self/smaps", encoding="ascii"):
        span = re.match(r"([0-9a-f]+)-([0-9a-f]+) ", line)
        if span:
            inside = int(span[1], 16) <= x.ctypes.data < int(span[2], 16)
        elif inside and line.startswith("AnonHugePages:"):
            return int(line.split()[1]) / 1024
    raise ValueError("no mapping holds this array")


def random_reads(x, idx):
    """Gather x at the indices: one load at a random address per index."""
    return lambda: x.take(idx)
