import datetime
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.supervise import Heartbeat
from lab.trainer import split
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.nn.parallel import DistributedDataParallel

PORT, STEPS, GLOBAL, BLOCK, DIES, EVERY = 29740, 300, 16, 32, 230, 50
FREEZE, LIMIT = 150, 2.0  # rank 1 stops making progress at step 150; the watchdog allows 2 s without a beat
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
                            timeout=datetime.timedelta(seconds=600))  # ten minutes, as patient as a real job
    tok, tokens = load_sample()
    data, _ = split(tokens)
    torch.manual_seed(1)
    model = DistributedDataParallel(TinyGPT(tok.vocab_size, d=32, block_size=BLOCK))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    start = resume(os.environ["CKPT"], model, opt, g)
    if rank == 0:
        print(f"attempt {attempt}: starts at step {start}")
    beat, progress = Heartbeat(f"{os.environ['CKPT']}/beat-{rank}.json"), {"step": start}

    def keep_beating():  # a thread of its own, so that a long step never looks like a dead worker
        while True:
            beat.beat(progress["step"])
            time.sleep(0.2)

    threading.Thread(target=keep_beating, daemon=True).start()
    for step in range(start, STEPS):
        progress["step"] = step
        if rank == 1 and step == FREEZE:
            print(f"rank 1 stops at step {step}", flush=True)
            time.sleep(3600)  # stuck, alive: a read that never returns, a device that stopped answering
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


def stale(root, limit):
    """The ranks whose heartbeat file is older than `limit` seconds, and every rank's last step."""
    beats = []
    for r in range(2):
        try:
            beats.append(json.loads(open(f"{root}/beat-{r}.json").read()))
        except (FileNotFoundError, json.JSONDecodeError):
            beats.append({"step": None, "time": time.time()})
    now = time.time()
    return [r for r, b in enumerate(beats) if now - b["time"] > limit], beats


def watch(root, give_up=10):
    """Launch, read the heartbeats ten times a second, and stop the whole job when a rank falls silent."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-port", str(PORT),
           "--monitor-interval", "0.1", "--log-dir", f"{root}/logs", __file__]
    job = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1", "CKPT": root})
    start = time.time()
    while job.poll() is None and time.time() - start < give_up:
        time.sleep(0.1)
        silent, beats = stale(root, LIMIT)
        if silent:
            late = time.time() - max(b["time"] for b in beats)
            print(f"watchdog: a rank is silent, last steps {[b['step'] for b in beats]}: stopping the job")
            print(f"noticed {late:.1f} s after the last beat")
            break
    else:
        print(f"watchdog: nothing noticed in {give_up} s")
    job.terminate()  # torchrun stops its workers, each in a session of its own, before it exits
    print(job.communicate()[0], end="")


if "RANK" in os.environ:
    train()
else:
    with tempfile.TemporaryDirectory() as root:
        watch(root)
