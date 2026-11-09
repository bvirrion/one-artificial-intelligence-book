import multiprocessing as mp
import os
import signal
import tempfile

from lab.objectstore import LocalObjectStore

PARTS = 4  # a checkpoint of four objects, one per rank


def move(root, src, dst, copied, go):
    """'Rename' a prefix the only way a store allows: copy each object, then delete the originals."""
    store = LocalObjectStore(root)
    keys = store.list(src)
    for key in keys:
        store.put(dst + key[len(src) :], store.get(key))
        copied.release()  # tell the parent one more object is copied,
        go.acquire()  # and wait until it lets this process go on
    for key in keys:
        store.delete(key)


print("lab.objectstore: a stand-in over a local directory, not a remote store")
with tempfile.TemporaryDirectory() as root:
    store = LocalObjectStore(root)
    for r in range(PARTS):
        store.put(f"staging/100/r{r}", bytes([r]) * 1000)
    ctx = mp.get_context("fork")
    copied, go = ctx.Semaphore(0), ctx.Semaphore(0)
    mover = ctx.Process(target=move, args=(root, "staging/100/", "ckpt/100/", copied, go))
    mover.start()
    copied.acquire()
    go.release()
    copied.acquire()  # two of the four objects are copied: the node dies now
    os.kill(mover.pid, signal.SIGKILL)
    mover.join()
    print(f"mover killed by signal {-mover.exitcode}")
    print("under staging/100/:", store.list("staging/100/"))
    print("under ckpt/100/   :", store.list("ckpt/100/"))
    print(f"a reader loading the newest checkpoint under ckpt/ finds {len(store.list('ckpt/100/'))} of {PARTS} parts")
