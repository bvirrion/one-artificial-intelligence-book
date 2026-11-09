import json
import time

import numpy as np
from lab.runcache import cache_dir

ROOT = cache_dir() / "pretraining-06" / "shards"
T, N = 64, 20_000
shards = json.loads((ROOT / "manifest.json").read_text())["shards"]
maps = [np.memmap(ROOT / s["file"], dtype=np.uint16, mode="r") for s in shards]
print(f"{len(maps)} shards mapped: {sum(m.nbytes for m in maps):,} bytes addressable, none read yet")


def random_windows(rng):
    """Each window from a random shard at a random offset."""
    for _ in range(N):
        i = int(rng.integers(len(maps)))
        offset = int(rng.integers(len(maps[i]) - T - 1))
        yield i, offset, np.array(maps[i][offset:offset + T + 1])


def windows_in_order():
    """Windows one after the other, shard after shard."""
    count = 0
    for i, m in enumerate(maps):
        for offset in range(0, len(m) - T - 1, T):
            yield i, offset, np.array(m[offset:offset + T + 1])
            count += 1
            if count == N:
                return


for name, source in (("random", random_windows(np.random.default_rng(0))), ("in order", windows_in_order())):
    start, blocks, last = time.perf_counter(), 0, None
    for i, offset, _ in source:
        block = (i, offset * 2 // 2**20)  # the file, and the MiB of it the window starts in
        blocks += block != last or name == "random"
        last = block
    print(f"{name:>9}: {N:,} windows in {time.perf_counter() - start:.2f} s; reads of 1 MiB needed: {blocks:,}")
