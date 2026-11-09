import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
import torch.nn.functional as F

PORT, D, H, ROWS = 29577, 64, 256, 512


def start(rank, world, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


class Copy(torch.autograd.Function):
    """The identity going forward; an all-reduce of the gradient coming back."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad


class Sum(torch.autograd.Function):
    """An all-reduce going forward; the identity coming back."""

    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


def worker(rank, world, port, queue):
    start(rank, world, port)
    torch.manual_seed(1)  # every rank draws the same whole block, then keeps a slice of it
    up, down = torch.nn.Linear(D, H), torch.nn.Linear(H, D)
    mine = slice(rank * (H // world), (rank + 1) * (H // world))
    a, a_bias = up.weight[mine].detach().requires_grad_(), up.bias[mine].detach().requires_grad_()
    b = down.weight[:, mine].detach().requires_grad_()  # row-parallel: a slice of the inputs, not the outputs
    x = torch.randn(ROWS, D, generator=torch.Generator().manual_seed(3), requires_grad=True)
    y = Sum.apply(F.linear(F.gelu(F.linear(Copy.apply(x), a, a_bias)), b)) + down.bias.detach()
    y.square().mean().backward()
    x_whole = x.detach().requires_grad_()
    whole = down(F.gelu(up(x_whole)))
    whole.square().mean().backward()
    apart = {"output": y - whole, "input gradient": x.grad - x_whole.grad,
             "up gradient": a.grad - up.weight.grad[mine], "down gradient": b.grad - down.weight.grad[:, mine]}
    queue.put((rank, {k: v.abs().max().item() for k, v in apart.items()}))
    dist.destroy_process_group()


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=60) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


print("a block of column-parallel then row-parallel layers, against the whole block: largest differences")
for i, world in enumerate((2, 4)):
    for rank, apart in enumerate(run(world, PORT + i)):
        print(f"{world} ranks, rank {rank}: " + ", ".join(f"{k} {v:.1e}" for k, v in apart.items()))
