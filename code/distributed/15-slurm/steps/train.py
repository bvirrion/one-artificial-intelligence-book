"""The trainer that this chapter's job scripts start: chapter 7's data parallelism on lab.ddp.

Its rank and the number of workers come from Slurm's variables. It saves every EVERY steps, and when it receives
SIGUSR1 it saves at once and stops with exit code 99, "saved, not finished". On SIGTERM it says how many steps are
lost, then ends as SIGTERM's default would. A checkpoint found at CKPT is loaded first. PACE makes each step last at
least that many seconds, so that a run meets a time limit at a step that depends little on the machine.
"""
import os
import signal
import sys
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

rank = int(os.environ.get("SLURM_PROCID", 0))  # srun sets it for each task; without srun, every copy is rank 0
world = int(os.environ.get("SLURM_NTASKS", 1))
port, steps, every = int(os.environ["PORT"]), int(os.environ.get("STEPS", 200)), int(os.environ.get("EVERY", 50))
ckpt, pace, crash = os.environ.get("CKPT"), float(os.environ.get("PACE", 0)), int(os.environ.get("CRASH_AT", -1))
warned, step, saved = [], 0, 0
signal.signal(signal.SIGUSR1, lambda num, frame: warned.append(num))


def save(at):
    global saved
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state(), "step": at},
               ckpt + ".tmp")
    os.replace(ckpt + ".tmp", ckpt)
    saved = at


def killed(num, frame):
    if rank == 0:
        print(f"rank 0: SIGTERM at step {step}, last save at step {saved}: {step - saved} steps lost", flush=True)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)  # end as the default would, so that the job sees a process killed by SIGTERM


if rank == 0:
    print(f"rank 0 of {world}: waiting for {world - 1} peers on port {port}", flush=True)
group = connect(rank, world, port)
tok, tokens = load_sample()
data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=32, block_size=32)
opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("LR", 3e-3)))
g, start = torch.Generator().manual_seed(2), 0
if ckpt and os.path.exists(ckpt):
    state = torch.load(ckpt)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    g.set_state(state["generator"])
    start = saved = state["step"]
if rank == 0:
    print(f"rank 0 of {world}: starts at step {start}", flush=True)
if ckpt:
    signal.signal(signal.SIGTERM, killed)
tick = time.monotonic()
for step in range(start, steps):
    if warned:
        if rank == 0 and ckpt:
            save(step)
            print(f"rank 0: warned at step {step}, saved, stopping", flush=True)
        sys.exit(99)
    if step == crash:  # a batch that no rank can use
        if rank == 0:
            print(f"rank 0: a bad batch at step {step}, exiting with code 1", flush=True)
        sys.exit(1)
    x, y = global_batch(data, g, world, 8 // world, 32, rank)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    all_reduce_mean(group, model.parameters())
    opt.step()
    tick += pace
    time.sleep(max(0.0, tick - time.monotonic()))
    if ckpt and rank == 0 and (step + 1) % every == 0:
        save(step + 1)  # silently: how many saves fit before a limit depends on the machine
signal.signal(signal.SIGUSR1, signal.SIG_IGN)  # finished: a warning that comes now must not kill the exit
if rank == 0:
    print(f"step {steps}: loss {loss.item():.3f}, weights {digest(model)}", flush=True)
