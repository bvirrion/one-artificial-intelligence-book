import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import split

PORT, BATCH, STEPS = 29975, 128, 50
tok, tokens = load_sample()
train_data, _ = split(tokens)


def train(world, rank, reduce):
    """SGD with momentum on a global batch of 128: this rank's share of it, the gradients averaged by `reduce`."""
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
    g = torch.Generator().manual_seed(100)
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, world, BATCH // world, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        reduce(model)
        opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def worker(rank, queue):
    group = connect(rank, 4, PORT, timeout=60)
    weights = train(4, rank, lambda model: all_reduce_mean(group, model.parameters()))
    queue.put((rank, weights.numpy()))


ctx = mp.get_context("fork")
queue = ctx.Queue()
procs = [ctx.Process(target=worker, args=(r, queue)) for r in range(4)]
for p in procs:
    p.start()
four = torch.from_numpy(sorted(queue.get(timeout=300) for _ in procs)[0][1])
for p in procs:
    p.join()
one = train(1, 0, lambda model: None)
print(f"global batch {BATCH}, {STEPS} steps: four ranks of 32 against one process of 128, "
      f"largest weight difference {(four - one).abs().max().item():.1e}")
