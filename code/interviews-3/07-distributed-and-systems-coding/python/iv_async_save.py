import threading

import torch


def snapshot_of(x):
    """A deep copy: tensors cloned, containers rebuilt, plain values kept."""
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: snapshot_of(v) for k, v in x.items()}
    return type(x)(map(snapshot_of, x)) if isinstance(x, (list, tuple)) else x


class AsyncSaver:
    """Copy the state on the training thread, write it on a background thread.
    One save in flight at most; a failed write is raised by save() or wait()."""

    def __init__(self, write):
        self.write, self.thread, self.error = write, None, None

    def _run(self, snapshot, step):
        try:
            self.write(snapshot, step)
        except Exception as e:  # noqa: BLE001  (kept for the training thread)
            self.error = e

    def save(self, state, step):
        self.wait()  # the previous write must finish: one copy in memory at most
        snapshot = snapshot_of(state)  # copied before save returns
        self.thread = threading.Thread(target=self._run, args=(snapshot, step))
        self.thread.start()

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            error, self.error = self.error, None
            raise error
