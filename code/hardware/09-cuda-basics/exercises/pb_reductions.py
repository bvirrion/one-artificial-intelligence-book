"""Weekend problem: one block sum written four ways, counted on lab.gpusim (warp instructions,
SIMT efficiency, shared-memory requests and wavefronts, bank conflicts, barriers, shuffles) and
compiled by nvcc for the registers and shared memory each needs. Counts, never times."""
from pathlib import Path

import common  # noqa: F401
import numpy as np
from lab.gpusim import Device
from nvcc import NVCC, resources
from s11_reduce_gpusim import block_sum as sequential
from s16_shuffle_gpusim import block_sum_shfl as shuffles

THREADS, n = 256, 1000


def modulo(t, n, x, partial):
    buf = t.shared("buf", THREADS)
    tid = t.threadIdx.x
    i = t.blockIdx.x * THREADS + tid
    buf[tid] = x[i] if i < n else 0.0
    yield t.syncthreads()
    s = 1
    while s < THREADS:
        if tid % (2 * s) == 0:
            buf[tid] += buf[tid + s]
        yield t.syncthreads()
        s *= 2
    if tid == 0:
        partial[t.blockIdx.x] = buf[0]


def strided(t, n, x, partial):
    buf = t.shared("buf", THREADS)
    tid = t.threadIdx.x
    i = t.blockIdx.x * THREADS + tid
    buf[tid] = x[i] if i < n else 0.0
    yield t.syncthreads()
    s = 1
    while s < THREADS:
        k = 2 * s * tid
        if k < THREADS:
            buf[k] += buf[k + s]
        yield t.syncthreads()
        s *= 2
    if tid == 0:
        partial[t.blockIdx.x] = buf[0]


def counts():
    """{name: Counters} of each kernel summing 1..1000 on gpusim."""
    dev = Device()
    x = dev.array(np.arange(1, n + 1, dtype=np.float32))
    blocks = (n + THREADS - 1) // THREADS
    out = {}
    for name, kernel in (("modulo", modulo), ("strided", strided), ("sequential", sequential),
                         ("shuffles", shuffles)):
        partial = dev.empty(blocks)
        out[name] = dev.launch(kernel, blocks, THREADS, n, x, partial)
        assert dev.to_host(partial).sum() == n * (n + 1) // 2
    return out



def main():
    fields = ["warp_instructions", "simt_efficiency", "shared_load_requests", "shared_wavefronts",
              "bank_conflicts", "barriers", "shuffles"]
    heads = ("warp instr", "SIMT eff", "smem loads", "wavefronts", "conflicts", "barriers",
             "shuffles")
    print(f"{'':12s}" + "".join(f"{h:>12s}" for h in heads))
    for name, c in counts().items():
        row = "".join(f"{getattr(c, f):12.3f}" if f == "simt_efficiency" else f"{getattr(c, f):12d}"
                      for f in fields)
        print(f"{name:12s}{row}")
    if NVCC is None:
        print("no nvcc: registers and shared memory not compiled")
        return
    found = resources(Path(__file__).with_name("pb_reductions.cu"))
    short = {k.removeprefix("_Z").lstrip("0123456789").split("iPK")[0]: v for k, v in found.items()}
    for name in ("modulo", "strided", "sequential", "shuffles"):
        r = short[name]
        print(f"ptxas {name:10s}: {r['registers']:2d} registers, {r['smem']:4d} bytes shared,"
              f" {r['spill_stores']} bytes spilled")


if __name__ == "__main__":
    main()
