"""Two ways to ask for huge pages and not get them, timed against a buffer that never
asked and one that asked properly, 256 MiB each: an mmap left at Python's default, a
shared mapping, advised before filling; and a private one advised after it was filled.
Measured on the laptop."""
import mmap

import numpy as np
from lab.timing import interleave, ratio_interval
from pages import HUGE, buffer, huge_mib, random_reads

MIB, N, SIZE = 2**20, 2**22, 256 * 2**20
bufs = {}


def shared():
    m = mmap.mmap(-1, SIZE + HUGE)                  # Python's default: MAP_SHARED
    start = -np.frombuffer(m, np.uint8).ctypes.data % HUGE
    m.madvise(mmap.MADV_HUGEPAGE, start, SIZE)      # advised before the first touch
    x = np.frombuffer(m, np.float32, count=SIZE // 4, offset=start)
    x[:] = 1.0
    return x


def late():
    x = buffer(SIZE, huge=None)                     # no advice: 4 KiB pages
    x.base.obj.madvise(mmap.MADV_HUGEPAGE)          # then advised: the whole map
    return x


MAKERS = {"never asked": lambda: buffer(SIZE, huge=False), "shared mapping": shared,
          "advised late": late, "asked properly": lambda: buffer(SIZE, huge=True)}
for name, make in MAKERS.items():
    bufs[name] = make()
idx = np.random.default_rng(0).integers(0, SIZE // 4, N)
runs = interleave({k: random_reads(x, idx) for k, x in bufs.items()},
                  rounds=9, repeat=3)
for name in bufs:
    r, lo, hi = ratio_interval(runs[name], runs["never asked"])
    print(f"{name:15s} {1e9 * runs[name].median / N:5.2f} ns a read, faster {r:.2f} "
          f"[{lo:.2f}, {hi:.2f}]; huge pages {huge_mib(bufs[name]):3.0f} MiB")
