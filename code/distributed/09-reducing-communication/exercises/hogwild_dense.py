"""Exercise 7: Hogwild! on TinyGPT, where every update writes every weight: four processes share one model, without
locks, against one process making the same 300 updates of 8 windows. Plain SGD; timings and digits vary by run."""
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

BATCH, BLOCK, WIDTH, UPDATES, RATE = 8, 32, 32, 300, 0.5
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def sgd(model, seed, steps, lock):
    opt = torch.optim.SGD(model.parameters(), lr=RATE)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        if lock is not None:
            lock.acquire()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()  # writes into the shared weights while the others read them
        if lock is not None:
            lock.release()


def train(workers, locked):
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    model.share_memory()
    ctx = mp.get_context("fork")
    lock = ctx.Lock() if locked else None
    start = time.perf_counter()
    procs = [ctx.Process(target=sgd, args=(model, 100 + w, UPDATES // workers, lock)) for w in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    return evaluate(model, val_data, BLOCK)[0], time.perf_counter() - start


for name, workers, locked in (("one process", 1, False), ("four, locked", 4, True), ("four, lock-free", 4, False),
                              ("four, lock-free", 4, False)):
    val, seconds = train(workers, locked)
    print(f"{name:>16s}: validation loss {val:.3f} in {seconds:5.2f} s")
