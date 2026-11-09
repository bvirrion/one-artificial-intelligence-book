import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
import torch.nn.functional as F

PORT, D, H, ROWS, STEPS = 29577, 64, 256, 512, 300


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


def gathered(t, world):
    parts = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(parts, t.detach())
    return torch.cat(parts, dim=1)


def worker(rank, world, port, same_seed, queue):
    start(rank, world, port)
    torch.manual_seed(1)  # every rank draws the same whole block, then keeps a slice of it
    up, down = torch.nn.Linear(D, H), torch.nn.Linear(H, D)
    mine = slice(rank * (H // world), (rank + 1) * (H // world))
    a, a_bias = up.weight[mine].detach().requires_grad_(), up.bias[mine].detach().requires_grad_()
    b = down.weight[:, mine].detach().requires_grad_()  # row-parallel: a slice of the inputs, not the outputs
    if same_seed:  # a mistake on purpose: every rank draws its own slice, from the same seed
        torch.manual_seed(1)
        up, down = torch.nn.Linear(D, H // world), torch.nn.Linear(H // world, D)
        a, a_bias, b = up.weight, up.bias, down.weight
    c = down.bias.detach().requires_grad_()
    x = torch.randn(ROWS, D, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(4)
    target = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Linear(H, D))(x).detach()
    opt = torch.optim.Adam([a, a_bias, b, c], lr=3e-3)
    ranks = []
    for step in range(STEPS + 1):
        hidden = F.gelu(F.linear(Copy.apply(x), a, a_bias))
        loss = (Sum.apply(F.linear(hidden, b)) + c - target).square().mean()
        if step in (0, STEPS):
            ranks.append(torch.linalg.matrix_rank(gathered(hidden, world)).item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    queue.put((rank, (ranks, loss.item())))
    dist.destroy_process_group()


def run(world, port, same_seed):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, same_seed, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=60) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


print(f"4 ranks, a block of width {H} learning another block's output for {STEPS} steps")
for i, same_seed in enumerate((False, True)):
    (before, after), loss = run(4, PORT + i, same_seed)[0]
    how = "every slice from one seed" if same_seed else "whole block drawn, then sliced"
    print(f"{how:31}: rank of the hidden layer {before} then {after}, loss {loss:.4f}")
