"""Every pair of ranks on chapter 2's mesh sends a small message back and forth 200 times. The link between ranks
1 and 3 is made flaky: one message in ten waits 20 ms more."""
import itertools
import multiprocessing as mp
import random
import time

import numpy as np
import torch
from lab.collectives import connect_mesh, recv, send

WORLD, PINGS, BAD = 4, 200, {1, 3}
PAIRS = list(itertools.combinations(range(WORLD), 2))  # one order for every rank, so no two ranks wait on each other


def ping(rank, port, out):
    group, rng, one = connect_mesh(rank, WORLD, port), random.Random(rank), torch.zeros(1)
    times = {}
    for a, b in PAIRS:
        if rank not in (a, b):
            continue
        other = b if rank == a else a
        for _ in range(PINGS):
            began = time.perf_counter()
            if rank == a:
                send(group, other, one)
                recv(group, other, one)
                times.setdefault((a, b), []).append(time.perf_counter() - began)
            else:
                recv(group, other, one)
                if {a, b} == BAD and rng.random() < 0.1:
                    time.sleep(0.02)  # the injected fault
                send(group, other, one)
    out.put(times)


def matrix(times, q):
    m = np.full((WORLD, WORLD), np.nan)
    for (a, b), t in times.items():
        m[a, b] = m[b, a] = np.percentile(t, q) * 1e6
    return m


if __name__ == "__main__":
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    ranks = [ctx.Process(target=ping, args=(r, 29793, out)) for r in range(WORLD)]
    for p in ranks:
        p.start()
    times = {k: v for _ in ranks for k, v in out.get().items()}
    for p in ranks:
        p.join()
    for q in (50, 95):
        print(f"round trip, percentile {q}, in microseconds")
        for row in matrix(times, q):
            print("  " + " ".join("     -" if np.isnan(v) else f"{v:6.0f}" for v in row))
