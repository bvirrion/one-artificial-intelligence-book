"""The host's stopwatch on an asynchronous device, on the model of devicequeue.py: a step of 40
kernels then loss.item(), in two regimes. The time each line takes on the host; then the same
step with a sync after every launch, which charges each kernel to its own line."""
from devicequeue import Queue


def run(kernel_us, sync_each):
    q = Queue(launch_us=5.0)
    for i in range(40):
        q.launch(f"k{i}", kernel_us)
        if sync_each:
            q.sync(f"after k{i}")
    q.sync("loss.item()")
    return q


for regime, kernel_us in (("compute-bound", 50.0), ("launch-bound", 2.0)):
    q = run(kernel_us, sync_each=False)
    launches = sum(end - start for start, end, label in q.host_rows if label != "loss.item()")
    wait = q.host_rows[-1][1] - q.host_rows[-1][0]
    busy = sum(end - start for start, end, _ in q.device_rows)
    print(f"{regime}: step {q.host:.0f} us, device busy {busy / q.host:.0%}")
    print(f"  host lines: 40 launches {launches:.0f} us, "
          f"loss.item() {wait:.0f} us ({wait / q.host:.0%})")
    blocking = run(kernel_us, sync_each=True)
    print(f"  with a sync after each launch: step {blocking.host:.0f} us "
          f"(+{blocking.host / q.host - 1:.0%}), each kernel's line {5.0 + kernel_us:.0f} us")
