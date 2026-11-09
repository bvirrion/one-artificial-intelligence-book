import datetime
import hashlib
import multiprocessing as mp
import textwrap

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.gpt import GPT, GPTConfig
from lab.trainer import split
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel, fully_shard
from torch.distributed.tensor import DTensor

PORT, BATCH, BLOCK, STEPS, WORLD = 29574, 8, 64, 3, 4
tok, tokens = load_sample()
train_data, _ = split(tokens)
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=4, block_size=BLOCK)


def make_model():
    torch.manual_seed(1)
    return GPT(cfg)


def digest_of(weights):
    return hashlib.sha256(weights.numpy().tobytes()).hexdigest()[:12]


def worker(rank, world, port, queue):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))
    try:
        FullyShardedDataParallel(make_model())
        refused = "nothing"
    except (RuntimeError, ValueError, AssertionError) as e:
        refused = f"{type(e).__name__}: {e}"
    model = make_model()
    mesh = init_device_mesh("cpu", (world,))
    for block in model.blocks:
        fully_shard(block, mesh=mesh)  # each block is a unit: gathered before its forward, dropped after
    fully_shard(model, mesh=mesh)  # the root: what is left, the embeddings, the last norm and the head
    gathered = []
    for block in model.blocks:  # how many values are whole, not slices, while a block runs
        block.register_forward_pre_hook(lambda m, args: gathered.append(
            sum(p.numel() for p in model.parameters() if not isinstance(p, DTensor))))
    w = model.blocks[0].attention.query.weight
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights = torch.cat([p.full_tensor().detach().reshape(-1) for p in model.parameters()])  # every rank
    queue.put((rank, (refused, type(w).__name__, tuple(w.shape), tuple(w.to_local().shape), max(gathered),
                      digest_of(weights))))
    dist.destroy_process_group()


def run(world, port):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


refused, kind, shape, local, most, fingerprint = run(WORLD, PORT)[0]
print("FullyShardedDataParallel on CPU:")
print(textwrap.fill(refused, 80, initial_indent="  ", subsequent_indent="  "))
print(f"blocks[0].attention.query.weight: a {kind} of shape {shape}, of which rank 0 holds {local}")
print(f"most values whole while a block runs: {most:,} of {sum(p.numel() for p in make_model().parameters()):,}")
print(f"weights after {STEPS} steps: {fingerprint}")
