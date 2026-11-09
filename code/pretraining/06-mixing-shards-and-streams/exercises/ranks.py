"""Exercise 3: the shards of each domain on each data-parallel rank, and when the smallest domain wraps on each."""
from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest

T, B = 64, 16
manifest = read_manifest(cache_dir() / "pretraining-06" / "shards")
sizes = manifest.domains()
books = sum(n for d, n in sizes.items() if d != "code")
WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}
stream = ShardStream(manifest, WEIGHTS)
for world in (1, 2, 4, 5, 8):
    try:
        ranks = [stream.for_rank(r, world) for r in range(world)]
    except ValueError as error:
        print(f"world {world}: ValueError: {error}")
        continue
    code = [sum(len(range(0, n - T, T)) for _, n in r.shards["code"]) for r in ranks]
    steps = [w / (B * 0.1) for w in code]
    print(f"world {world}: code shards per rank {[len(r.shards['code']) for r in ranks]}, code windows {code},"
          f" first epoch of code ends at step {[round(s) for s in steps]}")
