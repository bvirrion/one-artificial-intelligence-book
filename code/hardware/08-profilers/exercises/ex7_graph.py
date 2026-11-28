"""The launch-bound step of s11 replayed as one captured graph: one launch of 10 us for all 40
kernels, which then run back to back. The step time and the device's busy share, before and
after, in the model."""
import common  # noqa: F401
from devicequeue import Queue

for name, launches in (("40 launches", [("k", 2.0)] * 40), ("one graph", [("graph", 80.0)])):
    q = Queue(launch_us=5.0 if len(launches) > 1 else 10.0)
    for kernel, us in launches:
        q.launch(kernel, us)
    q.sync("loss.item()")
    busy = sum(end - start for start, end, _ in q.device_rows) / q.host
    print(f"{name:11s}: step {q.host:4.0f} us, device busy {busy:4.0%}")
