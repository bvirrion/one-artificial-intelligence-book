import tempfile
import time
from collections import Counter

import numpy as np
import torch
from lab.corpus import load_text
from lab.data import load_sample
from lab.shards import write_shards
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

T, SHARD_TOKENS, BATCH, WORLD = 32, 8192, 8, 4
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

    def __init__(self, manifest, refs, rank=0, world=1):
        self.manifest, self.refs, self.rank, self.world = manifest, refs, rank, world

    def __iter__(self):
        info = get_worker_info()  # None in the training process itself
        workers, worker = (info.num_workers, info.id) if info else (1, 0)
        reader, readers = self.rank * workers + worker, self.world * workers
        for i, ref in enumerate(self.refs):
            if ref[0] % readers == reader:  # shard j belongs to reader j mod (ranks x loader processes)
                yield i, torch.from_numpy(read(self.manifest, ref))


with tempfile.TemporaryDirectory() as tmp:
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = windows_of(manifest)
    order = [refs[i] for i in np.random.default_rng(0).permutation(len(refs))]
    counts, windows, steps = Counter(), [], []
    for rank in range(WORLD):
        ids = [i.tolist() for i, _ in DataLoader(Stream(manifest, order, rank, WORLD), batch_size=BATCH, num_workers=3)]
        counts.update(j for batch in ids for j in batch)
        windows.append(sum(len(batch) for batch in ids))
        steps.append(len(ids))
    exact = len(counts) == len(refs) and set(counts.values()) == {1}
    print(f"{WORLD} ranks x 3 loader processes: {sum(windows):,} windows read, "
          f"every one of {len(refs):,} exactly once: {exact}")
    print(f"windows per rank {windows}; batches per rank {steps}")
