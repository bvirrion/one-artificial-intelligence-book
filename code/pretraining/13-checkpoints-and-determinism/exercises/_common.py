"""The shards and the counting stream of s07, for the exercises."""
from collections import Counter

from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest

manifest = read_manifest(cache_dir() / "pretraining-13" / "shards")  # written by s06
WEIGHTS = manifest.domains()
BATCHES, T, B = 3_000, 64, 16


class Counting(ShardStream):
    """A ShardStream that counts, in self.read, how often each window of each shard reaches a batch."""

    def _tokens(self, domain, epoch, position, offset, T):
        path, _ = self.shards[domain][self.order(domain, epoch)[position]]
        self.read[path.name, offset] += 1
        return super()._tokens(domain, epoch, position, offset, T)


def job(resume, at=1_500):
    """Windows trained on over BATCHES batches by a job stopped before batch `at`; resume(old) builds the new stream."""
    counts = Counter()
    stream = Counting(manifest, WEIGHTS, seed=1, buffer=1024)
    stream.read = counts
    for b in range(BATCHES):
        if b == at:
            stream = resume(stream)
            stream.read = counts
        stream.batch(T, B)
    return counts


def report(name, counts):
    shards = {n for n, _ in counts}
    never = sum(s.file not in shards for s in manifest.shards)
    print(f"{name:<34}{len(counts):10,d} distinct{sum(n >= 2 for n in counts.values()):8,d} trained on twice"
          f"{never:5d} shards never read")
