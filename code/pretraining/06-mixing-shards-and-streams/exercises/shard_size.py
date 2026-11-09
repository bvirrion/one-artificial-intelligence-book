"""Exercise 5: the same buffer of 1,024 windows after a shuffle of the shard order, with shards of 4,096 to 262,144
tokens: how often a window has the domain of the one before, and what the buffer holds in memory."""
import numpy as np
from _step import run
from lab.runcache import cache_dir
from lab.shards import read_manifest

T, BUFFER = 64, 1024
ns = run("s06_buffer.py", stop="order = range")
manifest = read_manifest(cache_dir() / "pretraining-06" / "shards")
for size in (4096, 32768, 262144):
    shards = []  # (domain, windows) of each shard, had the domain been cut into shards of `size` tokens
    for domain, n in manifest.domains().items():
        shards += [(domain, len(range(0, min(size, n - i) - T, T))) for i in range(0, n, size)]
    order = np.random.default_rng(1).permutation(len(shards))
    epoch = [shards[i][0] for i in order for _ in range(shards[i][1])]
    seq = ns["through_buffer"](epoch, BUFFER, np.random.default_rng(0))
    print(f"shards of {size:7,d} tokens: {len(shards):4d} shards, P(same domain) {ns['same_as_previous'](seq):.3f}")
print(f"the buffer of {BUFFER} windows: {BUFFER * (T + 1) * 2:,} bytes of tokens,"
      f" or {BUFFER * 4 * 8:,} bytes as references")
