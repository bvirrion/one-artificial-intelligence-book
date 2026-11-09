"""Exercise 4: three ways to give 30 shards to 4 ranks x 3 loader processes, and the windows each rank gets."""
from collections import Counter

from shardset import shards

RANKS, WORKERS = 4, 3
READERS = RANKS * WORKERS

with shards() as (manifest, refs):
    per_shard = Counter(shard for shard, _ in refs)
    sizes = [per_shard[i] for i in range(len(manifest.shards))]
    modulo = [i % READERS for i in range(len(sizes))]
    rank_first = [(i % RANKS) * WORKERS + (i // RANKS) % WORKERS for i in range(len(sizes))]  # rank, then process
    for name, owner in (("shard j to reader j mod 12", modulo), ("shard j to rank j mod 4 first", rank_first)):
        reader_windows = [sum(s for s, o in zip(sizes, owner, strict=True) if o == r) for r in range(READERS)]
        rank_windows = [sum(reader_windows[r * WORKERS : (r + 1) * WORKERS]) for r in range(RANKS)]
        ratio = max(rank_windows) / min(rank_windows)
        print(f"{name:>30s}: windows per rank {rank_windows}, largest / smallest {ratio:.3f}")
    rank_windows = [len(refs[r::RANKS]) for r in range(RANKS)]
    opened = len({shard for shard, _ in refs[0::READERS]})
    print(f"{'window i to reader i mod 12':>30s}: windows per rank {rank_windows}, largest / smallest "
          f"{max(rank_windows) / min(rank_windows):.3f}; shards each reader opens: {opened} of {len(sizes)}")
