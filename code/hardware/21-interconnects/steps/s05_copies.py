"""Where the time goes. Both paths copy each message twice, out of the sender's memory and
into the receiver's; TCP also enters the kernel for every send and every recv. One copy of
each size timed on this core, against s02's and s04's one-way times. Measured on the laptop."""
import numpy as np
from lab.timing import measure
from pingpong import shm, tcp
from s02_fit import SIZES, repeat

src, dst = np.ones(8 * 2**20, np.uint8), np.empty(8 * 2**20, np.uint8)
copy = {n: measure(lambda n=n: np.copyto(dst[:n], src[:n]), repeat=repeat(n)).median
        for n in SIZES}
tcp_times, recvs = tcp(SIZES, repeat)
shm_times = shm(SIZES, repeat)
print("copies a way: TCP 2 (into the kernel, out of it), shared memory 2 (in, out)")
print(f"{'bytes':>10s} {'2 copies us':>12s} {'shm us':>9s} {'TCP us':>9s} {'recv calls':>11s}")
for n in SIZES:
    print(f"{n:10,d} {2e6 * copy[n]:12.2f} {1e6 * shm_times[n]:9.2f} "
          f"{1e6 * tcp_times[n]:9.2f} {recvs[n]:11.1f}")
