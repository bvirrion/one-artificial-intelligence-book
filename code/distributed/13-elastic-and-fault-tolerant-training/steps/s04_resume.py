import datetime
import os
import re
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.nn.parallel import DistributedDataParallel

PORT, STEPS, GLOBAL, BLOCK, DIES, EVERY = 29740, 300, 16, 32, 230, 50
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
    attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{PORT + 1 + attempt}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=10))  # a fresh port for every attempt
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
        if rank == 1 and step == DIES and attempt < 3:
            print(f"attempt {attempt}: rank 1 dies at step {step}", flush=True)
            os._exit(7)  # the worker's machine fails, in each of the first three attempts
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


def launch(*flags):
    """Run this file under torch.distributed.run with two workers; print what the workers print, and the verdict."""
    logs = tempfile.TemporaryDirectory()  # the launcher keeps a log directory per run: this one, removed below
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-port", str(PORT),
           "--monitor-interval", "0.1", "--log-dir", logs.name, *flags, __file__]
    done = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
    logs.cleanup()
    print(done.stdout, end="")
    print("launcher exit code:", done.returncode)
    report = done.stderr.split("=" * 60)  # the launcher's closing report, without times, host names and pids
    for line in (report[1] if len(report) > 2 else "").splitlines():
        if line.strip("- ") and line.split(":")[0].strip() not in ("time", "host", "error_file", "traceback"):
            line = re.sub(r"pid: \d+", "pid: N", line.replace(os.path.dirname(__file__) + "/", ""))
            print("  launcher |", " ".join(line.split()))
    return done


if "RANK" in os.environ:
    train()
else:
    with tempfile.TemporaryDirectory() as root:
        os.environ["CKPT"] = root
        out = launch("--max-restarts", "3").stdout
    starts = [int(s) for s in re.findall(r"starts at step (\d+)", out)]
    done = sum(end - start for start, end in zip(starts, [DIES] * 3 + [STEPS], strict=True))
    print(f"steps computed: {done:,} for {STEPS} steps of progress")
