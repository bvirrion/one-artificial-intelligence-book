"""A parent fills 256 MiB, as a data loader's main process fills its dataset, then forks two
workers: one reads every page, one writes one byte in every page. The page faults and time of
each worker, which reports them through a pipe. Measured on the laptop."""
import os
import time

import common  # noqa: F401
from pages import buffer
from s06_first_touch import faults

MIB = 2**20
x = buffer(256 * MIB, huge=False)
step = 4096 // 4                                              # one float per 4 KiB page


def worker(write):
    f0, t0 = faults(), time.perf_counter()
    if write:
        x[::step] += 1.0
    else:
        float(x[::step].sum())
    return f"{time.perf_counter() - t0:.3f} s, {faults() - f0:,d} page faults"


for write in (False, True):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                              # the worker
        os.write(w, worker(write).encode())
        os._exit(0)
    os.close(w)
    os.waitpid(pid, 0)
    print(f"worker that {'writes' if write else 'reads'}: {os.read(r, 200).decode()}")
    os.close(r)
