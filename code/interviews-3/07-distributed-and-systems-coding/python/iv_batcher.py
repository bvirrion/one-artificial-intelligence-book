import queue
import threading
import time
from concurrent.futures import Future


class Batcher:
    """Requests go into batches of at most max_batch, waiting at most max_wait
    seconds after a batch's first request; the model runs once per batch."""

    def __init__(self, model, max_batch, max_wait):
        self.q, self.model = queue.Queue(), model
        self.max_batch, self.max_wait = max_batch, max_wait
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, x):
        f = Future()
        self.q.put((x, f))
        return f

    def _loop(self):
        while True:
            batch = [self.q.get()]  # block for the first request of a batch
            deadline = time.monotonic() + self.max_wait
            while len(batch) < self.max_batch:
                left = max(0.0, deadline - time.monotonic())
                try:
                    batch.append(self.q.get(timeout=left))
                except queue.Empty:
                    break  # waited long enough: run what we have
            try:  # a short output fails this batch here, not the thread at the zip
                if len(ys := self.model([x for x, _ in batch])) != len(batch):
                    raise ValueError(f"{len(ys)} outputs for {len(batch)} inputs")
            except Exception as e:  # noqa: BLE001  (each caller in the batch gets it)
                for _, f in batch:
                    f.set_exception(e)
                continue
            for (_, f), y in zip(batch, ys, strict=True):
                f.set_result(y)
