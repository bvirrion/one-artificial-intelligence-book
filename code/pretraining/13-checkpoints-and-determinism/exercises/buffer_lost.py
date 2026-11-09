"""Exercise: a checkpoint that keeps the stream's cursors and generator but not its shuffle buffer."""
from _common import WEIGHTS, Counting, job, manifest, report


def full(old):
    new = Counting(manifest, WEIGHTS, seed=1, buffer=1024)
    new.load_state(old.state())
    return new


def no_buffer(old):
    new = Counting(manifest, WEIGHTS, seed=1, buffer=1024)
    new.load_state(old.state() | {"pending": []})
    return new


report("complete state", job(full))
report("buffer left out", job(no_buffer))
