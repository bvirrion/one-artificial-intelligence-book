"""Exercise 1: kill one rank just before or just after each request of a save, then look for the newest checkpoint."""
import multiprocessing as mp
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.collectives import connect_mesh
from lab.ddp import PeerLost
from lab.distckpt import commit, latest_complete, load_resharded, save_shard
from lab.objectstore import LocalObjectStore

PORT, WORLD, NUMEL = 29732, 4, 37_351


def state_of(step):
    return torch.arange(NUMEL, dtype=torch.float32) + step


class Mortal(LocalObjectStore):
    """A store whose process dies just before or just after the request on a key ending with `name`."""

    def __init__(self, root, name=None, when=None):
        super().__init__(root)
        self.name, self.when = name, when

    def _maybe_die(self, key, when):
        if self.name and key.endswith(self.name) and self.when == when:
            os._exit(9)

    def put(self, key, data):
        self._maybe_die(key, "before")
        super().put(key, data)
        self._maybe_die(key, "after")

    def put_if_absent(self, key, data):
        self._maybe_die(key, "before")
        created = super().put_if_absent(key, data)
        self._maybe_die(key, "after")
        return created


def worker(rank, bucket, kill):
    try:
        group = connect_mesh(rank, WORLD, PORT, timeout=20)
        for step in (200, 300):
            dying = kill is not None and kill[0] == rank and step == 300
            store = Mortal(bucket, *kill[1:]) if dying else LocalObjectStore(bucket)
            n = -(-NUMEL // WORLD)
            mine = F.pad(state_of(step), (0, WORLD * n - NUMEL)).chunk(WORLD)[rank]
            written = save_shard("run", step, rank, {"weights": mine}, extra={"step": step}, store=store)
            commit(group, "run", step, NUMEL, written, store=store)
    except PeerLost:
        os._exit(3)


def attempt(kill):
    with tempfile.TemporaryDirectory() as bucket:
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=worker, args=(r, bucket, kill)) for r in range(WORLD)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        store = LocalObjectStore(bucket)
        step = latest_complete("run", store=store)
        parts = [load_resharded("run", step, r, 3, store=store)["tensors"]["weights"] for r in range(3)]
        return step, torch.equal(torch.cat(parts)[:NUMEL], state_of(step))


POINTS = [(2, "shard-2", "before"), (2, "shard-2", "after"), (0, "shard-0", "after"), (0, "manifest.json", "before"),
          (0, "manifest.json", "after"), (0, "COMMIT", "before"), (0, "COMMIT", "after")]
if __name__ == "__main__":
    for rank, name, when in POINTS:
        step, good = attempt((rank, name, when))
        print(f"rank {rank} dies {when:6s} writing {name:13s}: newest complete step {step}, loads correctly: {good}")
