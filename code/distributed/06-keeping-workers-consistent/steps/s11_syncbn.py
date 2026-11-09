import datetime
import hashlib
import multiprocessing as mp
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.ddp import all_reduce_mean, connect

PORT, D, H, PER_RANK, STEPS = 29624, 16, 64, 8, 200
torch.manual_seed(0)
teacher = torch.randn(D, 1)
x_val = torch.randn(256, D)
y_val = torch.sin(x_val @ teacher / 4)


def make_model():
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.BatchNorm1d(H), torch.nn.Tanh(), torch.nn.Linear(H, 1))


def fingerprint(tensors):
    return hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in tensors)).hexdigest()[:12]


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    g = torch.Generator().manual_seed(2)  # one global batch per step, the same on every rank
    for _ in range(STEPS):
        x = torch.randn(world * PER_RANK, D, generator=g)[rank * PER_RANK : (rank + 1) * PER_RANK]
        loss = F.mse_loss(model(x), torch.sin(x @ teacher / 4))
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
    stats = [SimpleNamespace(grad=b, shape=b.shape, numel=b.numel) for b in model.buffers() if b.is_floating_point()]
    all_reduce_mean(group, stats)  # the running mean and variance, averaged over ranks in place
    model.eval()  # batch norm now uses its running statistics: the same on every rank
    with torch.no_grad():
        val = F.mse_loss(model(x_val), y_val).item()
    queue.put((rank, fingerprint(model.parameters()), fingerprint(model.buffers()), val))


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join()
    return results


dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{PORT + 1}", rank=0, world_size=1,
                        timeout=datetime.timedelta(seconds=5))
synced = torch.nn.SyncBatchNorm.convert_sync_batchnorm(make_model())
try:
    synced(torch.randn(PER_RANK, D))
except ValueError as error:
    print(f"SyncBatchNorm on this machine: ValueError: {error}")
dist.destroy_process_group()
for rank, weights, buffers, val in run(4, PORT):
    print(f"rank {rank}: weights {weights}, batch-norm statistics {buffers}, validation loss {val:.6f}")
