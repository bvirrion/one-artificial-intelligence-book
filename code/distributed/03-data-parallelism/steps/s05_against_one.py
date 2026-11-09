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

PORT, BATCH, BLOCK, WIDTH, STEPS = 29550, 32, 32, 32, 100
SHOW = (1, 2, 5, 10, 20, 50, 100)
tok, tokens = load_sample()
train_data, _ = split(tokens)


def start(rank, world, port):
    """Join a group of `world` processes; rank 0 hosts the address book at the port."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def make_model():
    torch.manual_seed(1)
    return TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)


def train(model, world, rank, steps, losses, weights=None):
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
        if weights is not None:  # every weight, flattened, after every step
            weights.append(torch.cat([p.detach().flatten() for p in model.parameters()]))


def worker(rank, world, port, queue):
    start(rank, world, port)
    model = DDP(make_model())
    losses, weights = [], []
    train(model, world, rank, STEPS, losses, weights)
    queue.put((rank, torch.stack(weights).numpy() if rank == 0 else None))  # numpy: tensors cannot outlive the child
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


one = []
train(make_model(), 1, 0, STEPS, [], one)  # one process, the whole global batch, no DDP
apart = {}
for i, world in enumerate((2, 4)):
    ddp = torch.from_numpy(run(world, PORT + i)[0])  # rank 0's weights after every step
    apart[world] = [(w - v).abs().max().item() for w, v in zip(ddp, one, strict=True)]
print("step   largest |w|   largest |w(2 ranks) - w(1)|   largest |w(4 ranks) - w(1)|")
for step in SHOW:
    print(f"{step:>4} {one[step - 1].abs().max():13.4f} {apart[2][step - 1]:29.2e} {apart[4][step - 1]:29.2e}")
