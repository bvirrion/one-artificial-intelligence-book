import io
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, STEPS, PORT, EVERY = 4, 600, 29500, 100
FREEZE = (1, 250)  # (rank, step)
RESUMES = {1: 200}  # attempt: the step it must resume from
UNBROKEN = "402d4466b1f9"
CKPT = os.path.join((TMP := tempfile.TemporaryDirectory()).name, "checkpoint.pt")  # removed at exit
sys.stdout.reconfigure(line_buffering=True)
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def save(state, die_midway=False):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data = buffer.getvalue()
    temporary = CKPT + ".tmp"
    with open(temporary, "wb") as f:
        f.write(data[: len(data) // 2])
        f.flush()
        if die_midway:
            os.kill(os.getpid(), signal.SIGKILL)
        f.write(data[len(data) // 2 :])
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, CKPT)


def worker(rank, port, attempt):
    try:
        train(rank, port, attempt)
    except PeerLost:
        os._exit(3)
    except RuntimeError as error:
        if rank == 0:
            print(f"cannot resume: {error}".split(". ")[0])
        os._exit(4)


def train(rank, port, attempt):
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
    assert start == RESUMES.get(attempt, 0), f"attempt {attempt} started at step {start}"
    group = connect(rank, WORLD, port, timeout=2.0)
    for step in range(start, STEPS):
        if (rank, step) == FREEZE and attempt == 0:
            os.kill(os.getpid(), signal.SIGSTOP)
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 and (step + 1) % EVERY == 0:
            save({"model": model.state_dict(), "opt": opt.state_dict(),
                  "generator": g.get_state(), "step": step + 1},
                 die_midway=attempt == 3 and step + 1 == 600)
    agree(group, digest(model))
    if rank == 0:
        print(f"val {evaluate(model, val_data, 32)[0]:.3f}  weights {digest(model)}")
        print("identical to the unbroken run:", digest(model) == UNBROKEN)


def run_world(port, attempt):
    ctx = mp.get_context("fork")
    workers = [ctx.Process(target=worker, args=(r, port, attempt)) for r in range(WORLD)]
    for p in workers:
        p.start()
    deadline = time.time() + 15
    while any(p.is_alive() for p in workers) and not any(p.exitcode for p in workers):
        time.sleep(0.01)
        if time.time() > deadline:
            print(f"attempt {attempt}: after 15 s nobody has died and nobody has finished")
            print("alive:", [p.is_alive() for p in workers])
            break
    for p in workers:
        p.join(timeout=0.5)
    killed = [r for r, p in enumerate(workers) if p.exitcode == -signal.SIGKILL]
    for p in workers:
        if p.is_alive():
            p.kill()
        p.join()
    if killed:
        print(f"attempt {attempt}: rank {killed[0]} was killed")
    elif any(p.exitcode == 3 for p in workers):
        print(f"attempt {attempt}: a worker gave up waiting for a peer")
    return all(p.exitcode == 0 for p in workers)


attempt = 0
while not run_world(PORT + attempt, attempt) and attempt < 9:
    attempt += 1
assert attempt == len(RESUMES), "the run was not interrupted as planned"
