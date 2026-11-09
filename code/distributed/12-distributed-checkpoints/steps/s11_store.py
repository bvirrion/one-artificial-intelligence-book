import multiprocessing as mp
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.collectives import connect_mesh
from lab.ddp import PeerLost
from lab.distckpt import commit, latest_complete, load_resharded, save_shard
from lab.objectstore import LocalObjectStore

PORT, WORLD, NUMEL = 29728, 4, 37_351  # a length no world here divides


def state_of(step):
    """A stand-in for the training state at `step`: one flat vector whose values say which step it is."""
    return torch.arange(NUMEL, dtype=torch.float32) + step


def worker(rank, bucket, steps, kill):
    try:
        group = connect_mesh(rank, WORLD, PORT, timeout=20)
        store = LocalObjectStore(bucket, latency=0.005)  # 5 ms per request, injected
        n = -(-NUMEL // WORLD)
        for step in steps:
            mine = F.pad(state_of(step), (0, WORLD * n - NUMEL)).chunk(WORLD)[rank]
            if kill == (rank, step):
                os._exit(9)  # dies before writing its shard
            written = save_shard("run-1", step, rank, {"weights": mine}, extra={"step": step}, store=store)
            commit(group, "run-1", step, NUMEL, written, store=store)
    except PeerLost:
        os._exit(3)


def run(bucket, steps, kill=None):
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(r, bucket, steps, kill)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


with tempfile.TemporaryDirectory() as bucket:
    run(bucket, (100, 200, 300), kill=(2, 300))
    store = LocalObjectStore(bucket)
    for step in (200, 300):
        print(f"keys of step {step}:", [k.rsplit("/", 1)[1] for k in store.list(f"run-1/step-{step:08d}/")])
    step = latest_complete("run-1", store=store)
    print("latest complete:", step)
    for world in (4, 3, 2, 1):
        reader = LocalObjectStore(bucket)
        parts = [load_resharded("run-1", step, r, world, store=reader)["tensors"]["weights"] for r in range(world)]
        same = torch.equal(torch.cat(parts)[:NUMEL], state_of(step))
        print(f"world {world}: equal to step {step}'s state: {same}; gets: {reader.stats['get']}")
