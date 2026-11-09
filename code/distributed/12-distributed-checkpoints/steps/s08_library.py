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
from lab.trainer import split
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

PORT, GLOBAL, BLOCK = 29724, 12, 32
tok, tokens = load_sample()
train_data, _ = split(tokens)
warnings.filterwarnings("ignore", "FSDP2-wrapped module")  # the model's output is a view; nothing changes it in place


def worker(rank, world, port, steps, load_from, save_to, queue):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=20))
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=BLOCK)
    fully_shard(model, mesh=init_device_mesh("cpu", (world,)))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g, start, losses = torch.Generator().manual_seed(2), 0, []
    if load_from:
        model_state, opt_state = get_state_dict(model, opt)
        state = {"model": model_state, "opt": opt_state, "step": torch.tensor(0), "generator": g.get_state()}
        dcp.load(state, checkpoint_id=load_from)  # each rank reads the pieces of its own slices
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["opt"])
        g.set_state(state["generator"])
        start = state["step"].item()
    for _ in range(start, steps):
        x, y = global_batch(train_data, g, world, GLOBAL // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        dist.all_reduce(loss := loss.detach())
        losses.append(loss.item() / world)
    if save_to:
        model_state, opt_state = get_state_dict(model, opt)
        dcp.save({"model": model_state, "opt": opt_state, "step": torch.tensor(steps), "generator": g.get_state()},
                 checkpoint_id=save_to)
    weights = torch.cat([p.full_tensor().detach().reshape(-1) for p in model.parameters()])
    queue.put((rank, hashlib.sha256(weights.numpy().tobytes()).hexdigest()[:12], losses[:1]))
    dist.destroy_process_group()


def run(world, steps, load_from=None, save_to=None):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, PORT, steps, load_from, save_to, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join()
    return results[0][1:]


with tempfile.TemporaryDirectory() as root:
    at_save, _ = run(4, 300, save_to=root)
    print("torch.distributed.checkpoint wrote:", {f: os.path.getsize(f"{root}/{f}") for f in sorted(os.listdir(root))})
    for world in (4, 2, 1):
        _, loss = run(world, 301, load_from=root)
        print(f"saved on 4, resumed on {world}: weights at save {at_save}, loss of step 301 {loss[0]:.6f}")
