"""Exercise 8: a stand-in for an asynchronous device. A worker thread runs 'kernels' from a queue, each a 2 ms
sleep; the host only enqueues them. A stopwatch on the host measures what the host did unless it waits."""
import queue
import threading
import time

work = queue.Queue()


def device():
    while True:
        kernel = work.get()
        if kernel is None:
            break
        time.sleep(kernel)  # the kernel runs on the device
        work.task_done()


threading.Thread(target=device, daemon=True).start()
for label, wait in (("no synchronisation", False), ("synchronised", True)):
    t0 = time.perf_counter()
    for _ in range(50):
        work.put(0.002)  # launch: returns at once
    if wait:
        work.join()  # what torch.cuda.synchronize does for a GPU
    host = time.perf_counter() - t0
    work.join()
    print(f"{label:19s} 50 kernels of 2 ms: {host * 1e3:6.1f} ms on the host's stopwatch")
work.put(None)
