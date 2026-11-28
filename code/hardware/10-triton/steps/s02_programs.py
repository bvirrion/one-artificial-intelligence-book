"""Inside a launch of 3 programs with tiles of 4: each program prints its id and its tile of
offsets. A Triton program is one instance of the kernel, working on a whole tile at once; the
same launch on lab.gpusim, written CUDA's way, is 12 threads of one element each."""
import numpy as np
import triton
import triton.language as tl
from lab.gpusim import Device


@triton.jit
def show(n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    tl.device_print("program", pid)
    tl.device_print("offsets", offsets)
    tl.device_print("mask", offsets < n)


show[(3,)](10, BLOCK=4)


def one_element(t, n, out):                    # CUDA's view: one thread, one element
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        out[i] = i


dev = Device()
c = dev.launch(one_element, 3, 4, 10, dev.zeros(10, dtype=np.int32))
print(f"gpusim, the same grid in CUDA's terms: {c.blocks} blocks x 4 = {c.threads} threads")
