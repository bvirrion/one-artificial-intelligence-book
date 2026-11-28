"""Filling a fresh 512 MiB buffer twice, on 4 KiB pages and on 2 MiB pages: the time of each
pass and the page faults it took, from getrusage. Measured on the laptop."""
import resource
import time

from pages import buffer

MIB = 2**20


def faults():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


if __name__ == "__main__":
    for huge in (False, True):
        x = buffer(512 * MIB, huge, fill=False)       # mapped and advised, not touched
        for n in (1, 2):
            f0, t0 = faults(), time.perf_counter()
            x[:] = 1.0
            took, f = time.perf_counter() - t0, faults() - f0
            print(f"{'2 MiB' if huge else '4 KiB'} pages, pass {n}: {1e3 * took:6.1f} ms, "
                  f"{f:7,d} page faults")
        del x                                         # unmapped before the next one
