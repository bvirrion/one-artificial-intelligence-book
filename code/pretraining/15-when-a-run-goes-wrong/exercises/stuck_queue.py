"""Exercise 8: a data worker whose producer died. The consumer waits on a queue that will never be filled again; a
timeout turns the hang into an error that says what it waited for."""
import queue
import threading
import time


def producer(q, batches, die_after):
    for i in range(batches):
        if i == die_after:
            raise RuntimeError("a corrupt record")  # the thread ends, and nobody else is told
        q.put(i)


q, got = queue.Queue(), []
threading.excepthook = lambda args: print(f"the producer's thread died: {args.exc_value}")
threading.Thread(target=producer, args=(q, 10, 6), daemon=True).start()
start = time.perf_counter()
try:
    for _ in range(10):
        got.append(q.get(timeout=2.0))  # without the timeout, this call never returns
except queue.Empty:
    print(f"no batch for 2 s after {len(got)} batches: the loader's producer is gone")
print(f"waited {time.perf_counter() - start:.0f} s")
