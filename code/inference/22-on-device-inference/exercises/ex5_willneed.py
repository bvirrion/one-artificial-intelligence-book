"""Exercise 5 (measured): touch every page of step 2's width-512 file through a map, cold, with and without asking
the kernel to read it ahead first (madvise WILLNEED), and warm."""
import mmap
import os
import time
from pathlib import Path

PATH = Path(__file__).resolve().parents[4] / ".lab-cache" / "engine" / "inf22-width512.oaiw"


def touch(advice, cold):
    fd = os.open(PATH, os.O_RDONLY)
    if cold:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # out of the page cache
    m = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    start = time.perf_counter()
    if advice:
        m.madvise(mmap.MADV_WILLNEED)
    advised = time.perf_counter()
    total = sum(m[i] for i in range(0, len(m), mmap.PAGESIZE))  # one byte a page, as a first token does
    done = time.perf_counter()
    m.close()
    os.close(fd)
    return 1000 * (advised - start), 1000 * (done - advised), total


for advice, cold in ((False, True), (True, True), (False, False)):
    a, t, _ = touch(advice, cold)
    print(f"{'cold' if cold else 'warm'}, {'WILLNEED' if advice else 'no advice'}: advice {a:6.2f} ms,"
          f" touching every page {t:6.2f} ms")
