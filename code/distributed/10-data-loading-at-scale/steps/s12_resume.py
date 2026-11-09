import tempfile
import time
from collections import Counter

import numpy as np
import torch
from lab.corpus import load_text
from lab.data import load_sample
from lab.shards import write_shards
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

T, SHARD_TOKENS, BATCH, WORLD, WORKERS, STOP = 32, 8192, 8, 2, 3, 100
tok, _ = load_sample()
paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
cut = int(0.9 * len(paragraphs))  # the last tenth is held out for validation
docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[:cut])]


def windows_of(manifest):
    """Every window of T + 1 tokens as (shard, offset); a shard's tail shorter than a window is dropped."""
    return [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]


def read(manifest, ref, latency=0.0):
    """The tokens of one window, read from its shard file; `latency` seconds stand for a slower storage tier."""
    time.sleep(latency)
    shard, offset = ref
    data = np.memmap(manifest.root / manifest.shards[shard].file, dtype=np.uint16, mode="r")
    return data[offset : offset + T + 1].astype(np.int64)


class Stream(IterableDataset):
    """The windows of `refs` in order, from the shards of this rank's loader process only."""

    def __init__(self, manifest, refs, rank=0, world=1, skip=None):
        self.manifest, self.refs, self.rank, self.world = manifest, refs, rank, world
        self.skip = skip or {}  # loader process -> windows it already delivered before a restart

    def __iter__(self):
        info = get_worker_info()  # None in the training process itself
        workers, worker = (info.num_workers, info.id) if info else (1, 0)
        reader, readers = self.rank * workers + worker, self.world * workers
        mine = [(i, ref) for i, ref in enumerate(self.refs) if ref[0] % readers == reader]
        for i, ref in mine[self.skip.get(worker, 0) :]:
            yield i, torch.from_numpy(read(self.manifest, ref))


def batches(manifest, order, rank, skip=None, stop=None):
    """The window indices of each batch the training process receives, up to `stop` batches or the end."""
    loader = DataLoader(Stream(manifest, order, rank, WORLD, skip), batch_size=BATCH, num_workers=WORKERS)
    return [i.tolist() for i, _ in zip((i for i, _ in loader), range(stop or len(order)), strict=False)]


with tempfile.TemporaryDirectory() as tmp:
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = windows_of(manifest)
    order = [refs[i] for i in np.random.default_rng(0).permutation(len(refs))]
    for rank in range(WORLD):
        full = batches(manifest, order, rank)  # one uninterrupted epoch of this rank
        mine = {j for ids in full for j in ids}
        before = batches(manifest, order, rank, stop=STOP)  # then the job stops, and restarts from saved state
        by_worker = Counter()
        for b, ids in enumerate(before):
            by_worker[b % WORKERS] += len(ids)  # batches arrive from the loader processes in turn
        plans = (("from the start", {}), ("with each process's own count", dict(by_worker)),
                 ("with the rank's count in every process", dict.fromkeys(range(WORKERS), BATCH * STOP)))
        for name, skip in plans:
            seen = Counter(j for ids in before + batches(manifest, order, rank, skip) for j in ids)
            print(f"rank {rank}, {len(mine):,} windows, resumed {name}: {len(mine - set(seen)):,} never seen, "
                  f"{sum(c > 1 for c in seen.values()):,} seen twice")
