"""Exercise 4: the largest swap that goes through when both ranks send first, found by doubling and then bisection."""
import multiprocessing as mp
import time

import torch
from lab.collectives import PeerLost, connect_mesh, recv, send

PORT, TIMEOUT = 29536, 2


def worker(rank, nbytes, queue):
    group = connect_mesh(rank, 2, PORT, timeout=TIMEOUT)
    t = torch.zeros(nbytes // 4)
    try:
        send(group, 1 - rank, t)  # both ranks send first ...
        recv(group, 1 - rank, t)  # ... then both receive
        queue.put(True)
    except PeerLost:
        queue.put(False)
        time.sleep(1)  # keep the socket open until the other rank has given up too


def goes_through(nbytes):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, nbytes, queue)) for r in range(2)]
    for p in workers:
        p.start()
    ok = all(queue.get(timeout=30) for _ in workers)
    for p in workers:
        p.join()
    return ok


for name in ("tcp_wmem", "tcp_rmem"):
    print(name, open(f"/proc/sys/net/ipv4/{name}").read().split())
low, high = 0, 1 << 20
while goes_through(high):
    low, high = high, 2 * high
    if high > 1 << 28:
        raise SystemExit("no hang up to 256 MB")
print(f"doubling: {low:,} bytes go through, {high:,} hang")
while high - low > 1 << 16:  # bisect to within 64 kB
    mid = (low + high) // 8 * 4  # a whole number of floats
    low, high = (mid, high) if goes_through(mid) else (low, mid)
print(f"threshold between {low:,} and {high:,} bytes each way")
