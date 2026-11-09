import json

import numpy as np
from lab.runcache import cache_dir

ROOT = cache_dir() / "pretraining-06" / "shards"
T = 64
shards = json.loads((ROOT / "manifest.json").read_text())["shards"]


def labels(order):
    """The domain of each window of an epoch, reading the shards in the given order."""
    return [shards[i]["domain"] for i in order for _ in range(0, shards[i]["tokens"] - T - 1, T)]


def through_buffer(items, size, rng):
    """A shuffle buffer: hold `size` items, emit a random one, put the next item in its place."""
    items, out = iter(items), []
    buffer = [x for _, x in zip(range(size), items, strict=False)]
    for x in items:
        j = int(rng.integers(len(buffer)))
        out.append(buffer[j])
        buffer[j] = x
    rng.shuffle(buffer)
    return out + buffer


def same_as_previous(seq):
    return np.mean([a == b for a, b in zip(seq, seq[1:], strict=False)])


order = np.random.default_rng(1).permutation(len(shards))  # the shards in a random order first
epoch = labels(order)
share = {d: epoch.count(d) / len(epoch) for d in dict.fromkeys(epoch)}
print(f"{len(epoch):,} windows in an epoch; if windows were independent, P(same domain as the previous) ="
      f" {sum(p * p for p in share.values()):.3f}")
print(f"{'buffer':>7}{'same domain':>13}{'first code window':>19}")
for size in (1, 16, 64, 256, 1024, 4096, 16384):
    seq = through_buffer(epoch, size, np.random.default_rng(0))
    print(f"{size:7d}{same_as_previous(seq):13.3f}{seq.index('code'):19,d}")
