"""The trainer that this chapter's pods run: chapter 7's data parallelism on lab.ddp, its rank from the pod's index.

An Indexed Job gives each pod JOB_COMPLETION_INDEX, which is the rank; WORLD is the number of pods. TIMEOUT bounds
rank 0's wait on a peer; the others learn that the group is gone when rank 0 leaves it. With CKPT it saves every
EVERY steps and resumes from what it finds; PACE makes each step last at least that many seconds. SIGTERM stops it at
once, even inside a wait on a peer.
"""
import os
import signal
import sys
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

rank, world = int(os.environ["JOB_COMPLETION_INDEX"]), int(os.environ["WORLD"])
port, steps, every = int(os.environ["PORT"]), int(os.environ.get("STEPS", 200)), int(os.environ.get("EVERY", 50))
ckpt, pace = os.environ.get("CKPT"), float(os.environ.get("PACE", 0))
timeout = float(os.environ["TIMEOUT"]) if "TIMEOUT" in os.environ else None


class Stopped(Exception):
    pass


def stopped(num, frame):
    raise Stopped  # raised inside whatever the process is doing, a socket wait included


signal.signal(signal.SIGTERM, stopped)
print(f"rank {rank} of {world} on {os.environ['HOSTNAME']}: joining the group on port {port}", flush=True)
try:
    group = connect(rank, world, port, timeout if rank == 0 else None)
    tok, tokens = load_sample()
    data, _ = split(tokens)
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g, start = torch.Generator().manual_seed(2), 0
    if ckpt and os.path.exists(ckpt):
        state = torch.load(ckpt)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
        start = state["step"]
    print(f"rank {rank}: starts at step {start}", flush=True)
    tick = time.monotonic()
    for step in range(start, steps):
        x, y = global_batch(data, g, world, 8 // world, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        tick += pace
        time.sleep(max(0.0, tick - time.monotonic()))
        if ckpt and rank == 0 and (step + 1) % every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state(),
                        "step": step + 1}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            print(f"rank 0: saved step {step + 1}", flush=True)
except PeerLost as e:  # a dead peer shows as an end of file or as a reset, whichever comes first
    said = "connection closed" if isinstance(e.__cause__, ConnectionResetError) else e
    print(f"rank {rank}: peer lost: {said}", flush=True)
    sys.exit(1)
except Stopped:
    print(f"rank {rank}: SIGTERM, stopping", flush=True)
    sys.exit(143)
print(f"rank {rank}: step {steps}: loss {loss.item():.3f}, weights {digest(model)}", flush=True)
