import json

import torch
from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest

ROOT = cache_dir() / "pretraining-06" / "shards"
manifest = read_manifest(ROOT)
sizes = manifest.domains()
books = sum(n for d, n in sizes.items() if d != "code")
WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}
print("files that differ from the manifest:", manifest.verify())

stream = ShardStream(manifest, WEIGHTS, seed=0, buffer=1024)
for _ in range(1500):  # 24,000 windows: code is in its second epoch
    stream.batch(64, 16)
saved = json.dumps(stream.state())
print(f"after 1,500 batches: epochs {stream.epochs()}; the state is {len(saved):,} bytes of JSON")
print("code's cursor:", stream.state()["cursor"]["code"], "and one buffered window:", stream.state()["pending"][0])
expected = [stream.batch(64, 16) for _ in range(100)]

resumed = ShardStream(read_manifest(ROOT), WEIGHTS, seed=0, buffer=1024)  # a new process would do the same
resumed.load_state(json.loads(saved))
same = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
           for a, b in zip(expected, (resumed.batch(64, 16) for _ in range(100)), strict=True))
print(f"the next 100 batches after a restore are identical: {same}")
try:
    ShardStream(manifest, WEIGHTS | {"news": 0.05})
except ValueError as error:
    print(f"a weight on a domain with no shards: ValueError: {error}")
ranks = [stream.for_rank(r, 4) for r in range(4)]
print("shards of code per rank, of 4:", [len(r.shards["code"]) for r in ranks])
