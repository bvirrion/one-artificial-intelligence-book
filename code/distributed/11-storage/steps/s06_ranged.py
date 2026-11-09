import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from lab.objectstore import LocalObjectStore

RECORDS, RECORD, WANTED, LATENCY = 4096, 4096, 64, 0.010  # a 16 MiB shard; 64 records wanted; 10 ms per request


def whole(store, wanted):
    data = store.get("shard-0")  # one request, the whole object
    return [data[i * RECORD : (i + 1) * RECORD] for i in wanted]


def ranged(store, wanted, threads=1):
    """One ranged get per record, `threads` requests in flight at a time."""
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(lambda i: store.get("shard-0", i * RECORD, (i + 1) * RECORD), wanted))


print("lab.objectstore: a stand-in over a local directory, 10 ms injected per request")
with tempfile.TemporaryDirectory() as root:
    LocalObjectStore(root).put("shard-0", np.random.default_rng(0).bytes(RECORDS * RECORD))
    wanted = np.random.default_rng(1).choice(RECORDS, WANTED, replace=False).tolist()
    print("how                        requests   MiB moved      ms")
    for name, read in (("whole object", whole), ("ranged, 1 at a time", ranged),
                       ("ranged, 4 in flight", lambda s, w: ranged(s, w, 4)),
                       ("ranged, 16 in flight", lambda s, w: ranged(s, w, 16))):
        store = LocalObjectStore(root, latency=LATENCY)
        start = time.perf_counter()
        records = read(store, wanted)
        elapsed = time.perf_counter() - start
        assert records == whole(LocalObjectStore(root), wanted)
        print(f"{name:25s}  {store.stats['get']:8d}   {store.stats['bytes_out'] / 2**20:9.2f}   {1000 * elapsed:5.0f}")
