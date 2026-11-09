"""Four workers; one is lost; the other three meet again and continue from the checkpoint, resharded to three."""
import datetime
import hashlib
import multiprocessing as mp
import os
import tempfile
import warnings

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.supervise import rendezvous
from lab.trainer import split
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

PORT, STEPS, GLOBAL, BLOCK, EVERY, DIES = 29767, 300, 24, 32, 50, 130  # 24 sequences: 4 x 6, and 3 x 8
MIN, MAX, TIMEOUT = 3, 4, 1.0  # continue with three or four workers
tok, tokens = load_sample()
data, _ = split(tokens)
warnings.filterwarnings("ignore", "FSDP2-wrapped module")


def state(model, opt, g, step):
    model_state, opt_state = get_state_dict(model, opt)
    return {"model": model_state, "opt": opt_state, "generator": g.get_state(), "step": torch.tensor(step)}


def run(root, rank, world, port, dies):
    """Train from the newest complete checkpoint to STEPS on `world` workers."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=10))
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=BLOCK)
    fully_shard(model, mesh=init_device_mesh("cpu", (world,)))  # each worker holds 1/world of every tensor
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g, start = torch.Generator().manual_seed(2), 0
    done = sorted(d for d in os.listdir(root) if os.path.exists(f"{root}/{d}/.metadata"))
    if done:
        saved = state(model, opt, g, 0)
        dcp.load(saved, checkpoint_id=f"{root}/{done[-1]}")  # each worker reads the pieces of its new slices
        set_state_dict(model, opt, model_state_dict=saved["model"], optim_state_dict=saved["opt"])
        g.set_state(saved["generator"])
        start = saved["step"].item()
    per_rank, rest = divmod(GLOBAL, world)
    assert rest == 0, f"a global batch of {GLOBAL} does not divide among {world} workers"
    if rank == 0:
        print(f"  {world} workers, {per_rank} sequences each, start at step {start}", flush=True)
    for step in range(start, STEPS):
        if step == dies:
            print(f"  a worker is lost at step {step}", flush=True)
            os._exit(1)
        x, y = global_batch(data, g, world, per_rank, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % EVERY == 0:
            dcp.save(state(model, opt, g, step + 1), checkpoint_id=f"{root}/step-{step + 1:06d}")
    dist.all_reduce(loss := loss.detach())
    weights = torch.cat([p.full_tensor().detach().reshape(-1) for p in model.parameters()])
    if rank == 0:
        print(f"  step {STEPS}: loss {loss.item() / world:.4f}, weights "
              f"{hashlib.sha256(weights.numpy().tobytes()).hexdigest()[:12]}", flush=True)
    dist.destroy_process_group()


def member(root, hint, port, dies):
    """Meet, train; if a peer is lost, meet again with whoever is left."""
    while True:
        rank, world, generation = rendezvous(f"{root}/rendezvous", hint, MIN, MAX, TIMEOUT)
        if rank == 0:
            print(f"generation {generation}:", flush=True)
        try:
            return run(root, rank, world, port + generation, dies if hint == 3 else None)
        except RuntimeError:  # the collective failed: chapter 7's peer loss
            if rank == 0:
                print("  rank 0: a collective failed", flush=True)
            dist.destroy_process_group()


def job(dies, port):
    with tempfile.TemporaryDirectory() as root:
        procs = [mp.get_context("fork").Process(target=member, args=(root, h, port, dies)) for h in range(4)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()


if __name__ == "__main__":
    print("unbroken run")
    job(None, PORT)
    print("worker 3 is lost at step", DIES)
    job(DIES, PORT + 1)
