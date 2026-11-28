"""The queue model of s11 with a launch cost of 5 us and kernels of 1 to 100 us: the device's
busy share and the share of the step the host's stopwatch charges to loss.item()."""
import common  # noqa: F401
from devicequeue import Queue

for kernel_us in (1, 2, 5, 10, 20, 50, 100):
    q = Queue(launch_us=5.0)
    for i in range(40):
        q.launch(f"k{i}", kernel_us)
    q.sync("loss.item()")
    busy = sum(end - start for start, end, _ in q.device_rows) / q.host
    wait = (q.host_rows[-1][1] - q.host_rows[-1][0]) / q.host
    print(f"kernel {kernel_us:3d} us: step {q.host:5.0f} us, device busy {busy:4.0%}, "
          f"loss.item() {wait:4.0%}")
