"""Exercise 24.5: how long a cached prompt may wait for its next hit before keeping it cost
more than recomputing it, on each GPU at two shares of peak for the prefill, and in a host
memory assumed to cost a tenth as much a gigabyte-hour as the GPU's."""
from common import step

s = step("s08_cache.py")
for gpu in s["gpus"]().values():
    for mfu in (1.0, 0.5):
        prefill = s["prefill_per_million"](gpu, mfu)
        hbm = prefill / s["kept_per_million"](gpu, 1)
        print(f"{gpu['name']:13} prefill at {mfu:4.0%}: break-even {hbm:4.1f} s in GPU memory, "
              f"{10 * hbm:5.1f} s in host memory")
