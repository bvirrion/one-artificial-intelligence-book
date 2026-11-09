"""Exercise 5: four workers train to step 300, then two workers finish. Prints what the solution quotes."""
import multiprocessing as mp
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

GLOBAL, STEPS, PORT = 32, 600, 29600
CKPT = os.path.join((TMP := tempfile.TemporaryDirectory()).name, "checkpoint.pt")  # removed at exit
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def worker(rank, world, first, last, port):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    if first:
        state = torch.load(CKPT)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
    group = connect(rank, world, port)
    for _ in range(first, last):
        x, y = global_batch(train_data, g, world, GLOBAL // world, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
    if rank == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state()}, CKPT)
        print(f"{world} workers to step {last}: val {evaluate(model, val_data, 32)[0]:.3f}  weights {digest(model)}")


def world_run(world, first, last, port):
    ctx = mp.get_context("fork")
    workers = [ctx.Process(target=worker, args=(r, world, first, last, port)) for r in range(world)]
    for p in workers:
        p.start()
    for p in workers:
        p.join()


world_run(4, 0, 300, PORT)
world_run(2, 300, STEPS, PORT + 1)
