import datetime
import os
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.nn.parallel import DistributedDataParallel

PORT, STEPS, GLOBAL, BLOCK = 29740, 300, 16, 32
SHOWN = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RESTART_COUNT",
         "TORCHELASTIC_MAX_RESTARTS")


def train():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{PORT + 1 + attempt}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=10))  # a fresh port for every attempt
    if rank == 0:
        print("rank 0 sees:", {k: os.environ[k] for k in SHOWN})
    tok, tokens = load_sample()
    data, _ = split(tokens)
    torch.manual_seed(1)
    model = DistributedDataParallel(TinyGPT(tok.vocab_size, d=32, block_size=BLOCK))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x, y = global_batch(data, g, world, GLOBAL // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    if rank == 0:
        print(f"attempt {attempt}: reached step {STEPS}, loss {loss.item():.3f}, weights {digest(model.module)}")
    dist.destroy_process_group()


def launch(*flags):
    """Run this file under torch.distributed.run with two workers; print what the workers print, and the verdict."""
    logs = tempfile.TemporaryDirectory()  # the launcher keeps a log directory per run: this one, removed below
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-port", str(PORT),
           "--monitor-interval", "0.1", "--log-dir", logs.name, *flags, __file__]
    done = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    logs.cleanup()
    print(done.stdout, end="")
    print("launcher exit code:", done.returncode)
    return done


if "RANK" in os.environ:
    train()
else:
    launch()
