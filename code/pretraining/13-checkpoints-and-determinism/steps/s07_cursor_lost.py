from collections import Counter

from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest

manifest = read_manifest(cache_dir() / "pretraining-13" / "shards")  # the shards of the previous listing
WEIGHTS = manifest.domains()
BATCHES, T, B = 3_000, 64, 16  # 48,000 windows: 83 % of the corpus


class Counting(ShardStream):
    """A ShardStream that counts, in self.read, how often each window of each shard reaches a batch."""

    def _tokens(self, domain, epoch, position, offset, T):
        path, _ = self.shards[domain][self.order(domain, epoch)[position]]
        self.read[path.name, offset] += 1
        return super()._tokens(domain, epoch, position, offset, T)


def read(restarts, keep_cursor):
    """Windows trained on, per (shard, offset), in BATCHES batches of a job restarted before each batch in restarts."""
    counts, stream = Counter(), None
    for b in range(BATCHES):
        if b == 0 or b in restarts:
            state = stream.state() if stream is not None and keep_cursor else None
            stream = Counting(manifest, WEIGHTS, seed=1, buffer=1024)  # a new process
            stream.read = counts
            if state is not None:
                stream.load_state(state)
        stream.batch(T, B)
    return counts


runs = {"straight": read(set(), True), "cursor kept": read({1500}, True), "cursor lost": read({1500}, False)}
print("restart at batch 1,500   windows trained on   distinct   twice or more   shards never read")
for name, counts in runs.items():
    shards = {name for name, _ in counts}
    never = sum(s.file not in shards for s in manifest.shards)
    twice = sum(n >= 2 for n in counts.values())
    print(f"{name:<24}{sum(counts.values()):13,d}{len(counts):11,d}{twice:13,d}{never:20d}")
print("cursor lost, shards never read per domain:", ", ".join(
    f"{d} {sum(s.domain == d and s.file not in {n for n, _ in runs['cursor lost']} for s in manifest.shards)}"
    f" of {sum(s.domain == d for s in manifest.shards)}" for d in WEIGHTS))
