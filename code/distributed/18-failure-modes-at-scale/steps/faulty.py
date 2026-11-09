"""Chapter 14's four-rank trainer with injected faults, for the steps of this chapter. run(port, **options) starts the
four ranks on lab.ddp and returns each rank's log: its times, its gradient fingerprints and the weights it ends with.

Faults, all off by default: slow=r, rank r computes 30 per cent longer; flaky=(r, p), rank r's sends wait 200 ms
with probability p; flip=(r, step, bit), rank r flips one bit of one gradient value at that step, or of one weight
with flip=(r, step, bit, "weight"); bad=(m, p, bit), machine m is mercurial: at each step, and in each canary it
runs, it flips that bit with probability p.
"""
import hashlib
import multiprocessing as mp
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab import ddp
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, INDEX = 4, 1000  # INDEX: the gradient value a fault hits, in the query weights
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flip(t, bit):
    """Flip one bit of one float32 value of t, in place: bit 31 is the sign, 30 to 23 the exponent, 22 to 0 the
    fraction. Returns the value before and after."""
    cell = t.reshape(-1)[INDEX : INDEX + 1]
    before = cell.item()
    cell.numpy().view(np.uint32)[0] ^= np.uint32(1 << bit)
    return before, cell.item()


def fingerprint(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:8]


def canary(fault, rng):
    """A fixed computation that every machine runs the same way; a mercurial machine's fault can change it."""
    out = torch.randn(64, 64, generator=torch.Generator().manual_seed(7)) @ torch.ones(64, 64)
    if fault and rng.random() < fault[1]:
        flip(out, fault[2])
    return fingerprint(out)


def plain_mean(group, parameters, step, log):
    all_reduce_mean(group, parameters)


def worker(rank, port, out, steps=400, seed=1, start=0, machines=None, canary_every=0, save_every=0, folder=None,
           resume=None, pairs=False, reduce=plain_mean, **faults):
    machine = (machines or range(WORLD))[rank]
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g, rng = torch.Generator().manual_seed(seed + 1), random.Random(1000 + machine)  # rng: the machine's own luck
    if resume:
        state = torch.load(resume)
        model.load_state_dict(state["model"]), opt.load_state_dict(state["opt"]), g.set_state(state["data"])
    if faults.get("flaky", (None,))[0] == rank:
        send, p = ddp._send, faults["flaky"][1]
        ddp._send = lambda conn, payload: (time.sleep(0.2) if rng.random() < p else None, send(conn, payload))
    bad = faults.get("bad") if faults.get("bad", (None,))[0] == machine else None
    group = connect(rank, WORLD, port)
    log = {"compute": [], "wait": [], "loss": [], "grad": {}, "mean": {}, "canary": {}, "fired": [], "flipped": None,
           "saved": {}, "machine": machine}
    where = faults.get("flip", ())[3:] or ("grad",)
    for step in range(start, steps):
        if save_every and step % save_every == 0 and rank == 0:
            log["saved"][step] = digest(model)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "data": g.get_state()},
                       f"{folder}/step-{step}.pt")
        began = time.perf_counter()
        if faults.get("flip", (None,))[:2] == (rank, step) and where == ("weight",):
            with torch.no_grad():
                log["flipped"] = flip(model.attention.query.weight, faults["flip"][2])
        x, y = global_batch(train_data, g, WORLD // 2 if pairs else WORLD, 32, 32, rank // 2 if pairs else rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        if faults.get("slow") == rank:
            time.sleep(0.3 * (time.perf_counter() - began))
        grad = model.attention.query.weight.grad
        if faults.get("flip", (None,))[:2] == (rank, step) and where == ("grad",):
            log["flipped"] = flip(grad, faults["flip"][2])
        if bad and rng.random() < bad[1]:
            flip(grad, bad[2])
            log["fired"].append(step)
        log["grad"][step] = fingerprint(grad)
        reduced = time.perf_counter()
        reduce(group, model.parameters(), step, log)
        log["loss"].append(loss.item())
        log["compute"].append(reduced - began)
        log["wait"].append(time.perf_counter() - reduced)
        log["mean"][step] = fingerprint(grad)
        opt.step()
        if canary_every and (step + 1) % canary_every == 0:
            log["canary"][step + 1] = canary(bad, rng)
    log["weights"], log["val"] = digest(model), evaluate(model, val_data, 32)[0]
    if rank == 0:
        log["flat"] = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().copy()
    out.put((rank, log))


def run(port, **options):
    """Run the four ranks to the end; return their logs, by rank, and whether chapter 14's agree would pass."""
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    ranks = [ctx.Process(target=worker, args=(r, port, out), kwargs=options) for r in range(WORLD)]
    for p in ranks:
        p.start()
    logs = dict(out.get() for _ in ranks)
    for p in ranks:
        p.join()
    return logs, len({log["weights"] for log in logs.values()}) == 1
