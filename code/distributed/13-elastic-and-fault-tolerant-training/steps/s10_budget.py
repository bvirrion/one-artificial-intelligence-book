import datetime
import os
import re
import subprocess
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.supervise import RestartPolicy
from lab.trainer import split
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.nn.parallel import DistributedDataParallel

PORT, STEPS, GLOBAL, BLOCK, POISON, EVERY = 29740, 300, 16, 32, 212, 50
SHOWN = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RESTART_COUNT",
         "TORCHELASTIC_MAX_RESTARTS")


def save(root, model, opt, g, step):
    model_state, opt_state = get_state_dict(model, opt)
    dcp.save({"model": model_state, "opt": opt_state, "generator": g.get_state(), "step": torch.tensor(step)},
             checkpoint_id=f"{root}/step-{step:06d}")


def resume(root, model, opt, g):
    """Load the newest checkpoint whose .metadata, the library's marker, exists; its step, or 0 if there is none."""
    done = sorted(d for d in os.listdir(root) if os.path.exists(f"{root}/{d}/.metadata"))
    if not done:
        return 0
    model_state, opt_state = get_state_dict(model, opt)
    state = {"model": model_state, "opt": opt_state, "generator": g.get_state(), "step": torch.tensor(0)}
    dcp.load(state, checkpoint_id=f"{root}/{done[-1]}")
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["opt"])
    g.set_state(state["generator"])
    return state["step"].item()


def train():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    attempt = int(os.environ["ATTEMPT"])  # counted by our own supervisor now
    port = PORT + 1 + attempt % 25  # a fresh port for every attempt, within the 25 we own
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=10))
    tok, tokens = load_sample()
    data, _ = split(tokens)
    torch.manual_seed(1)
    model = DistributedDataParallel(TinyGPT(tok.vocab_size, d=32, block_size=BLOCK))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    start = resume(os.environ["CKPT"], model, opt, g)
    if rank == 0:
        print(f"attempt {attempt}: starts at step {start}")
    for step in range(start, STEPS):
        if rank == 1 and step == POISON:  # the same record, every time the run reaches it
            print(f"attempt {attempt}: rank 1 fails at step {step}", flush=True)
            raise ValueError(f"record {step} of shard 3 cannot be decoded")
        x, y = global_batch(data, g, world, GLOBAL // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % EVERY == 0:
            save(os.environ["CKPT"], model, opt, g, step + 1)
    if rank == 0:
        print(f"attempt {attempt}: reached step {STEPS}, loss {loss.item():.3f}, weights {digest(model.module)}")
    dist.destroy_process_group()


def launch(root, attempt):
    """One attempt: torchrun with no restarts of its own; what the workers printed, and whether it succeeded."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-port", str(PORT),
           "--monitor-interval", "0.1", "--max-restarts", "0",
           "--log-dir", f"{root}/logs", __file__]
    done = subprocess.run(cmd, capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1", "CKPT": root, "ATTEMPT": str(attempt)})
    return done.stdout, done.returncode == 0


def supervise(root, policy):
    attempt, start = 0, time.time()
    while True:
        out, ok = launch(root, attempt)
        failed = re.findall(r"fails at step (\d+)", out)
        print(f"attempt {attempt}: {'finished' if ok else 'failed at step ' + failed[0]}")
        if ok:
            return
        delay = policy.next_delay(attempt)
        if delay is None:
            print(f"budget spent after {attempt + 1} attempts, {time.time() - start:.0f} s: stop, and page a person")
            return
        print(f"  waiting {delay:.2f} s")
        time.sleep(delay)
        attempt += 1


if "RANK" in os.environ:
    train()
else:
    with tempfile.TemporaryDirectory() as root:
        supervise(root, RestartPolicy(max_attempts=3, base=0.5, cap=4.0, seed=0))
    policy = RestartPolicy(max_attempts=8, base=10, cap=600, seed=0)  # a production policy, in seconds
    print(f"{'retry':>5} {'ceiling':>8} {'drawn':>7} {'total':>7}")
    total = 0.0
    for attempt in range(9):
        delay = policy.next_delay(attempt)
        if delay is None:
            print(f"{attempt:>5}  budget spent: page after {total / 60:.1f} minutes of waiting")
            break
        total += delay
        print(f"{attempt:>5} {min(600, 10 * 2**attempt):>7}s {delay:>6.0f}s {total:>6.0f}s")
