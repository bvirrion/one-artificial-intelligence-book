import multiprocessing as mp
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.collectives import connect_mesh
from lab.ddp import PeerLost
from lab.distckpt import commit, latest_complete, prune, save_shard
from lab.objectstore import LocalObjectStore

PORT, WORLD, NUMEL = 29728, 4, 37_351  # a length no world here divides


def state_of(step):
    """A stand-in for the training state at `step`: one flat vector whose values say which step it is."""
    return torch.arange(NUMEL, dtype=torch.float32) + step


def worker(rank, bucket, steps, kill, order):
    try:
        group = connect_mesh(rank, WORLD, PORT, timeout=20)
        store = LocalObjectStore(bucket, latency=0.005)  # 5 ms per request, injected
        n = -(-NUMEL // WORLD)
        for step in steps:
            mine = F.pad(state_of(step), (0, WORLD * n - NUMEL)).chunk(WORLD)[rank]
            if order == "room first" and rank == 0:  # make room: delete the old checkpoints, then write
                for key in store.list("run-1/"):
                    if f"/step-{step:08d}/" not in key:
                        store.delete(key)
            if kill == (rank, step):
                os._exit(9)  # dies before writing its shard
            written = save_shard("run-1", step, rank, {"weights": mine}, extra={"step": step}, store=store)
            commit(group, "run-1", step, NUMEL, written, store=store)
            if order == "commit first" and rank == 0:  # the new checkpoint exists: now delete the old
                prune("run-1", keep=1, store=store)
    except PeerLost:
        os._exit(3)


def run(bucket, steps, kill, order):
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(r, bucket, steps, kill, order)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


for order, kill in (("commit first", None), ("room first", (2, 300)), ("commit first", (2, 300))):
    with tempfile.TemporaryDirectory() as bucket:
        run(bucket, (100, 200, 300), kill, order)
        store = LocalObjectStore(bucket)
        held = sorted({int(k[11:19]) for k in store.list("run-1/")})
        died = "rank 2 died at step 300" if kill else "no failure"
        print(f"{order}, {died}: steps on the store {held}, latest complete {latest_complete('run-1', store=store)}")
