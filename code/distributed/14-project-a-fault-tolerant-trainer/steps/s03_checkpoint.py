import multiprocessing as mp
import os
import tempfile

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, STEPS, PORT, EVERY = 4, 600, 29500, 100
CKPT = os.path.join((TMP := tempfile.TemporaryDirectory()).name, "checkpoint.pt")  # removed at exit
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def save(state):
    torch.save(state, CKPT)


def worker(rank, port):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    start = 0
    if os.path.exists(CKPT):
        state = torch.load(CKPT)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
        start = state["step"]
        if rank == 0:
            print(f"resumed at step {start}")
    group = connect(rank, WORLD, port)
    for step in range(start, STEPS):
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 and (step + 1) % EVERY == 0:
            save({"model": model.state_dict(), "opt": opt.state_dict(),
                  "generator": g.get_state(), "step": step + 1})
    agree(group, digest(model))
    if rank == 0:
        print(f"val {evaluate(model, val_data, 32)[0]:.3f}  weights {digest(model)}")


def run_world(port):
    ctx = mp.get_context("fork")
    workers = [ctx.Process(target=worker, args=(r, port)) for r in range(WORLD)]
    for p in workers:
        p.start()
    for p in workers:
        p.join()


run_world(PORT)
