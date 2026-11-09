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


windows = sum((s.tokens - 1) // T for s in manifest.shards)  # every window the corpus holds
print(f"the corpus holds {windows:,} windows; the job reads {BATCHES * B:,}")
print("restarts   distinct windows trained on, cursor kept   cursor lost   share of the corpus, cursor lost")
for restarts in (0, 1, 3, 7, 15, 31, 63):
    at = {BATCHES * (i + 1) // (restarts + 1) for i in range(restarts)}  # evenly spaced
    kept, lost = len(read(at, True)), len(read(at, False))
    print(f"{restarts:8d}{kept:22,d}{lost:22,d}{lost / windows:20.3f}")
