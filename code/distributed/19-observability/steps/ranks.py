"""Chapter 14's four ranks again, on chapter 2's mesh, with each step cut into five timed phases. run(port, hook=...)
calls hook(rank, step, info, group) after every step; info holds the loss and the phases' durations, in seconds, and
what finish(rank, group, tracer) returns at the end comes back from run, by rank."""
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.collectives import all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split
from telemetry import Tracer

WORLD = 4
tok, tokens = load_sample()
train_data, _ = split(tokens)


def worker(rank, port, out, steps, hook, finish, skew, timeout):
    try:
        group = connect_mesh(rank, WORLD, port, timeout=timeout)
        torch.manual_seed(1)
        model = TinyGPT(tok.vocab_size, d=32, block_size=32)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(2)
        shift = skew.get(rank, 0.0)  # an injected error in this rank's clock, in seconds
        tracer = Tracer(rank, clock=lambda: time.perf_counter() + shift)
        for step in range(steps):
            with tracer.span("data", step):
                x, y = global_batch(train_data, g, WORLD, 32, 32, rank)
            with tracer.span("forward", step):
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            with tracer.span("backward", step):
                opt.zero_grad()
                loss.backward()
            with tracer.span("all-reduce", step):
                params = list(model.parameters())
                mean = all_reduce(group, torch.cat([p.grad.reshape(-1) for p in params]))
                start = 0
                for p in params:
                    p.grad.copy_(mean[start : start + p.numel()].reshape(p.shape))
                    start += p.numel()
            with tracer.span("optimiser", step):
                opt.step()
            phases = {e["name"]: e["dur"] / 1e6 for e in tracer.events[-5:]}
            if hook:
                hook(rank, step, {"loss": loss.item(), **phases}, group)
        out.put((rank, finish(rank, group, tracer) if finish else None))
    except Exception as e:  # a rank that fails reports how, instead of leaving the launcher waiting
        said = "connection closed" if isinstance(e.__cause__, ConnectionResetError) else e  # reset or EOF: a race
        out.put((rank, f"failed: {type(e).__name__}: {said}"))


def run(port, steps=200, hook=None, finish=None, skew=None, timeout=60):
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    args = (port, out, steps, hook, finish, skew or {}, timeout)
    ranks = [ctx.Process(target=worker, args=(r, *args)) for r in range(WORLD)]
    for p in ranks:
        p.start()
    results = dict(out.get() for _ in ranks)
    for p in ranks:
        p.join()
    return results
