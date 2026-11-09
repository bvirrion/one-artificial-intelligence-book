import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.nn.parallel import DistributedDataParallel as DDP

PORT, BATCH, BLOCK, WIDTH, STEPS = 29550, 32, 32, 32, 3
tok, tokens = load_sample()
train_data, _ = split(tokens)


def start(rank, world, port):
    """Join a group of `world` processes; rank 0 hosts the address book at the port."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def make_model():
    torch.manual_seed(1)
    return TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)


def train(model, world, rank, steps, losses):
    """The loop of one process, on this rank's slice of each global batch; `losses` keeps what it reached."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(steps):
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())


def worker(rank, world, port, queue):
    start(rank, world, port)
    model = DDP(make_model())
    order = []  # the names of the parameters, in the order their gradients are complete
    for name, p in model.module.named_parameters():
        p.register_post_accumulate_grad_hook(lambda p, name=name: order.append(name))
    x, y = global_batch(train_data, torch.Generator().manual_seed(2), world, BATCH // world, BLOCK, rank)

    def gradient():
        model.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    with model.no_sync():  # a backward pass without the all-reduce
        own = gradient()
    order.clear()
    after = gradient()
    mean = own.clone()
    dist.all_reduce(mean)
    mean /= world
    queue.put((rank, ((after - own).abs().max().item(), (after - mean).abs().max().item(), order)))
    dist.destroy_process_group()


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


results = run(4, PORT)
print("largest difference between p.grad after backward and")
for rank, (from_own, from_mean, _) in enumerate(results):
    print(f"  rank {rank}: its own gradient {from_own:.2e}, the mean of all four {from_mean:.2e}")
print("gradients complete, in order:", ", ".join(results[0][2]))
