"""Chapter 14's four ranks on chapter 2's mesh, writing chapter 19's structured log and chapter 12's sharded
checkpoints, with faults to drill on. start(port, folder, **options) launches the ranks; each step every rank appends
one line {"rank", "step", "loss", "gnorm", "time"} to folder/log.jsonl. The ranks stop together after `steps`, or at
the first step after a file folder/STOP appears. finish(handle) returns, by rank, the steps done and the weights digest.

Faults, all off by default: nan=(r, s), rank r's gradient holds a NaN at step s; freeze=(r, s), rank r stops at step
s and never answers again; wrong=(r, s), from step s rank r sends minus six times its gradient, a machine that
computes wrong numbers that look right.
"""
import json
import math
import multiprocessing as mp
import os
import time

import torch
import torch.nn.functional as F
from lab import distckpt
from lab.collectives import all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD = 4
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def unflat(model, vector):
    start = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(vector[start : start + p.numel()].reshape(p.shape))
            start += p.numel()


def fresh(seed=1):
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    return model, torch.optim.AdamW(model.parameters(), lr=3e-3), torch.Generator().manual_seed(seed + 1)


def load(folder, step, seed=1):
    """The model, optimiser and data generator saved at `step`, whole, on one process."""
    model, opt, g = fresh(seed)
    state = distckpt.load_resharded(f"{folder}/ckpt", step, 0, 1)
    unflat(model, state["tensors"]["params"])
    opt.load_state_dict(state["extra"]["opt"])
    g.set_state(state["extra"]["data"])
    return model, opt, g


def keep_two(folder):
    return distckpt.prune(f"{folder}/ckpt", keep=2)


def save(group, folder, step, model, opt, g, retain):
    v = flat(model)
    n = -(-v.numel() // WORLD)
    r = group.rank
    extra = {"opt": opt.state_dict(), "data": g.get_state()}
    written = distckpt.save_shard(f"{folder}/ckpt", step, r, {"params": v[r * n : (r + 1) * n]}, extra=extra)
    distckpt.commit(group, f"{folder}/ckpt", step, v.numel(), written)
    if r == 0:
        retain(folder)


def worker(rank, port, folder, steps, start, every, retain, nan, freeze, wrong):
    try:
        group = connect_mesh(rank, WORLD, port, timeout=60)
        model, opt, g = load(folder, start) if start else fresh()
        log = os.open(f"{folder}/log.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        done = start
        for step in range(start, steps):
            if every and step % every == 0 and step > start:
                save(group, folder, step, model, opt, g, retain)
            stop = all_reduce(group, torch.tensor([float(os.path.exists(f"{folder}/STOP"))]), op="sum", algo="star")
            if stop.item() > 0:
                break
            if freeze == (rank, step):
                time.sleep(3600)
            x, y = global_batch(train_data, g, WORLD, 32, 32, rank)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            grad = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
            if nan == (rank, step):
                grad[-1] = math.nan  # the head's last bias: every logit uses it
            if wrong and wrong[0] == rank and step >= wrong[1]:
                grad = -6 * grad
            line = {"rank": rank, "step": step, "loss": loss.item(), "gnorm": grad.norm().item(), "time": time.time()}
            os.write(log, (json.dumps(line) + "\n").encode())
            unflat_grads(model, all_reduce(group, grad))
            opt.step()
            done = step + 1
        os.close(log)
        return rank, {"done": done, "weights": digest(model)}
    except Exception as e:  # a rank that fails reports how
        return rank, {"failed": f"{type(e).__name__}: {e}"}


def unflat_grads(model, vector):
    start = 0
    for p in model.parameters():
        p.grad.copy_(vector[start : start + p.numel()].reshape(p.shape))
        start += p.numel()


def _run(out, *args):
    out.put(worker(*args))


def start(port, folder, steps=300, begin=0, every=25, retain=keep_two, nan=None, freeze=None, wrong=None):
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    args = (port, folder, steps, begin, every, retain, nan, freeze, wrong)
    ranks = [ctx.Process(target=_run, args=(out, r, *args)) for r in range(WORLD)]
    for p in ranks:
        p.start()
    return ranks, out


def finish(handle, timeout=None):
    """Each rank's result, or, for ranks still running after `timeout` seconds, kill them all and say so."""
    ranks, out = handle
    results = {}
    deadline = None if timeout is None else time.monotonic() + timeout
    while len(results) < len(ranks):
        try:
            rank, result = out.get(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
            results[rank] = result
        except Exception:  # the queue's Empty: time is up
            for p in ranks:
                p.kill()
            for r in range(len(ranks)):
                results.setdefault(r, {"killed": True})
    for p in ranks:
        p.join()
    return results


def run(port, folder, timeout=None, **options):
    return finish(start(port, folder, **options), timeout)


def read_log(folder, since=0):
    """The whole lines appended to folder/log.jsonl from byte `since` on, and the offset to read from next."""
    try:
        with open(f"{folder}/log.jsonl", "rb") as f:
            f.seek(since)
            data = f.read()
    except FileNotFoundError:
        return [], since
    whole = data[: data.rfind(b"\n") + 1]
    return [json.loads(line) for line in whole.splitlines()], since + len(whole)


def val_loss(folder, step):
    return evaluate(load(folder, step)[0], val_data, 32)[0]
