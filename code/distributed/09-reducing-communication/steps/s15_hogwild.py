import multiprocessing as mp
import time

import numpy as np
import torch

N, D, NNZ, EPOCHS, RATE, WORKERS = 40_000, 10_000, 10, 3, 0.2, 4


def problem(seed=0):
    """Sparse logistic regression: each example touches 10 of 10,000 weights, as in the setting of Hogwild!'s proof."""
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(D, NNZ, replace=False) for _ in range(N)])
    val = rng.standard_normal((N, NNZ)).astype(np.float32)
    truth = rng.standard_normal(D).astype(np.float32)
    y = (np.sum(val * truth[idx], 1) + 0.5 * rng.standard_normal(N) > 0).astype(np.float32)
    return idx, val, y


idx, val, y = problem()


def loss(w):
    z = np.sum(val * w[idx], 1)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def sgd(w, rows, lock):
    """Plain SGD, one example at a time, read and written in place; with a lock around each update, or none."""
    for i in rows:
        j, v = idx[i], val[i]
        if lock is not None:
            lock.acquire()
        z = float(v @ w[j])
        w[j] -= RATE * (1 / (1 + np.exp(-z)) - y[i]) * v  # another process may write w[j] between the read and here
        if lock is not None:
            lock.release()


def train(workers, locked):
    """`workers` processes share one weight vector; each epoch they split a shuffled order of the examples."""
    shared = torch.zeros(D).share_memory_()
    lock = mp.get_context("fork").Lock() if locked else None
    rng = np.random.default_rng(1)
    start = time.perf_counter()
    for _ in range(EPOCHS):
        parts = np.array_split(rng.permutation(N), workers)
        procs = [mp.get_context("fork").Process(target=sgd, args=(shared.numpy(), part, lock)) for part in parts]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    return loss(shared.numpy()), time.perf_counter() - start


print(f"{N:,} examples, {D:,} weights, {NNZ} per example, {EPOCHS} epochs; loss at zero {loss(np.zeros(D)):.5f}")
RUNS = (("one process", 1, False), ("four, locked", WORKERS, True), ("four, lock-free", WORKERS, False),
        ("four, lock-free", WORKERS, False))
for name, workers, locked in RUNS:
    final, seconds = train(workers, locked)
    print(f"{name:>16s}: training loss {final:.5f} in {seconds:5.2f} s")
