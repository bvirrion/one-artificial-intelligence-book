"""Exercise 7: each rank adds its own noise, so each rank has private random state. Prints what the solution quotes."""
import multiprocessing as mp
import os
import signal
import tempfile
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, STEPS, EVERY, PORT = 4, 200, 50, 29700
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def private(directory, rank):
    return os.path.join(directory, f"private{rank}.pt")


def shared(directory):
    return os.path.join(directory, "checkpoint.pt")


def train(rank, port, attempt, directory, per_rank, kill):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    torch.manual_seed(100 + rank)
    start = 0
    if os.path.exists(shared(directory)):
        state = torch.load(shared(directory))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
        start = state["step"]
        if per_rank:
            torch.set_rng_state(torch.load(private(directory, rank)))
    group = connect(rank, WORLD, port)
    for step in range(start, STEPS):
        if kill and attempt == 0 and (rank, step) == (2, 120):
            os.kill(os.getpid(), signal.SIGKILL)
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.grad += 1e-3 * torch.randn_like(p.grad)
        all_reduce_mean(group, model.parameters())
        opt.step()
        if (step + 1) % EVERY == 0:
            if per_rank:
                torch.save(torch.get_rng_state(), private(directory, rank) + ".tmp")
                os.replace(private(directory, rank) + ".tmp", private(directory, rank))
            if rank == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "generator": g.get_state(), "step": step + 1}, shared(directory) + ".tmp")
                os.replace(shared(directory) + ".tmp", shared(directory))
    agree(group, digest(model))
    if rank == 0:
        print(f"val {evaluate(model, val_data, 32)[0]:.3f}  weights {digest(model)}")


def worker(*args):
    try:
        train(*args)
    except PeerLost:
        os._exit(3)


def run(port, per_rank, kill):
    with tempfile.TemporaryDirectory() as directory:  # removed when the run ends
        ctx = mp.get_context("fork")
        for attempt in range(3):
            args = [(r, port + attempt, attempt, directory, per_rank, kill) for r in range(WORLD)]
            workers = [ctx.Process(target=worker, args=a) for a in args]
            for p in workers:
                p.start()
            while all(p.is_alive() for p in workers):
                time.sleep(0.01)
            for p in workers:
                p.join(timeout=0.5)
            for p in workers:
                if p.is_alive():
                    p.kill()
                p.join()
            if all(p.exitcode == 0 for p in workers):
                return


print("unbroken:")
run(PORT, False, False)
print("killed, no private random state saved:")
run(PORT + 10, False, True)
print("killed, every rank's random state saved:")
run(PORT + 20, True, True)
