"""Kills from outside, at random moments, saving every 20 steps. Each seed must still reach the target."""
import multiprocessing as mp
import os
import random
import signal
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

WORLD, STEPS, EVERY, PORT, KILLS = 4, 600, 20, 29900, 3
UNBROKEN = "402d4466b1f9"
tok, tokens = load_sample()
train_data, _ = split(tokens)
sys.stdout.reconfigure(line_buffering=True)


def save(state, path):
    with open(path + ".tmp", "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def train(rank, port, path, result):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    start = 0
    if os.path.exists(path):
        state = torch.load(path)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
        start = state["step"]
    group = connect(rank, WORLD, port, timeout=5.0)
    for step in range(start, STEPS):
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 and (step + 1) % EVERY == 0:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state(), "step": step + 1}
            save(state, path)
    agree(group, digest(model))
    if rank == 0:
        with open(result, "w", encoding="utf8") as f:
            f.write(digest(model))


def worker(*args):
    try:
        train(*args)
    except PeerLost:
        os._exit(3)


def run(seed):
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as directory:  # removed when the run ends
        path, result = os.path.join(directory, "checkpoint.pt"), os.path.join(directory, "result.txt")
        ctx = mp.get_context("fork")
        kills = 0
        for attempt in range(KILLS + 3):
            port = PORT + 10 * seed + attempt
            workers = [ctx.Process(target=worker, args=(r, port, path, result)) for r in range(WORLD)]
            for p in workers:
                p.start()
            deadline = time.time() + rng.uniform(0.5, 2.5) if kills < KILLS else float("inf")
            while any(p.is_alive() for p in workers) and not any(p.exitcode for p in workers):
                time.sleep(0.005)
                if time.time() > deadline:
                    os.kill(workers[rng.randrange(WORLD)].pid, signal.SIGKILL)
                    kills += 1
                    deadline = float("inf")
            for p in workers:
                p.join(timeout=0.5)
            for p in workers:
                if p.is_alive():
                    p.kill()
                p.join()
            if os.path.exists(result):
                break
        with open(result, encoding="utf8") as f:
            return kills, f.read()


for seed in range(4):
    kills, weights = run(seed)
    print(f"seed {seed}: {kills} outside kills, weights {weights}, identical {weights == UNBROKEN}")
