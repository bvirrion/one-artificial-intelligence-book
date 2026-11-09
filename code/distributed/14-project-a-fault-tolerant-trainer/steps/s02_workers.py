import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, STEPS, PORT = 4, 600, 29500
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def worker(rank, port):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    group = connect(rank, WORLD, port)
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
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
run_world(PORT + 1)
