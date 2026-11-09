"""Exercise 6: two jobs that both believe they own run-1 save and commit step 300 at the same moment."""
import multiprocessing as mp
import tempfile
from collections import Counter

import torch
from lab.collectives import connect_mesh
from lab.distckpt import commit, load_resharded, save_shard
from lab.objectstore import LocalObjectStore

PORT, ROUNDS = 29737, 20


def job(which, bucket, start, created):
    """A one-rank job; job 0 saves 1,000 values of 0.0, job 1 saves 1,200 values of 1.0."""
    group = connect_mesh(0, 1, PORT + which)
    store = LocalObjectStore(bucket, latency=0.002)
    numel = 1_000 + 200 * which
    written = save_shard("run-1", 300, 0, {"weights": torch.full((numel,), float(which))}, store=store)
    start.wait()
    created[which] = commit(group, "run-1", 300, numel, written, store=store)


if __name__ == "__main__":
    ctx, outcomes = mp.get_context("fork"), Counter()
    for _ in range(ROUNDS):
        with tempfile.TemporaryDirectory() as bucket:
            start, created = ctx.Barrier(2), ctx.Array("b", 2)
            procs = [ctx.Process(target=job, args=(w, bucket, start, created)) for w in range(2)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            try:
                w = load_resharded("run-1", 300, 0, 1, store=LocalObjectStore(bucket))["tensors"]["weights"]
                loaded = f"loads job {int(w[0])}'s {w.numel():,} values"
            except ValueError as error:
                loaded = f"refuses: {str(error).split(': ', 1)[1]}"
            outcomes[(sum(created), loaded)] += 1
    for (n, loaded), count in sorted(outcomes.items()):
        print(f"{count:2d} of {ROUNDS} rounds: COMMIT created by {n} job; the reader {loaded}")
