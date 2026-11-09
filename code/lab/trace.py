"""Generated request traces for Book 10: seeded generators only, no trace file read or downloaded.

    trace = poisson_trace(rate=10, seconds=30, prompt=(8, 24), output=(16, 96))   # fixed, uniform or a named mix
    trace = chat_trace(seconds=60, rate=2.0, block=2048)                          # multi-turn sessions, shared prefixes
    describe(trace)                                                                # counts, quantiles, prefix hit rate
    prompt_tokens(trace[0])                                                        # the prompt's token ids

A Request has an arrival time t in seconds from the start, a prompt length and an output length in tokens, a tenant,
and its prefix: one chained 64-bit hash per full block of BLOCK tokens of the prompt. Two prompts that start with the
same blocks carry the same hashes, and prompt_tokens derives each block's tokens from its hash, so a cache keyed by the
hashes and one keyed by the tokens agree. The lengths are lognormal mixes scaled to the model's block; they are made
up, with round parameters, and fitted to nothing.
"""
import hashlib
import math
import random
from dataclasses import dataclass

import numpy as np

BLOCK = 16
MIXES = {  # (median, sigma) of the new prompt tokens and of the output, for a block of 2048; scaled with the block
    "chat": ((120, 1.0), (200, 0.7)),
    "code": ((400, 0.9), (250, 0.8)),
    "agent": ((300, 1.2), (60, 0.6)),
}


@dataclass(frozen=True)
class Request:
    t: float
    prompt: int
    output: int
    tenant: int = 0
    prefix: tuple = ()
    session: int | None = None
    turn: int = 0


def chain(previous: int, label: str) -> int:
    """The next block's hash: 64 bits of sha256 of the previous hash and a label."""
    return int.from_bytes(hashlib.sha256(f"{previous}:{label}".encode()).digest()[:8], "little")


def _blocks(start: int, labels) -> list[int]:
    out, h = [], start
    for label in labels:
        h = chain(h, label)
        out.append(h)
    return out


def prompt_tokens(req: Request, vocab: int = 512) -> list[int]:
    """The prompt's ids: each full block from its hash, the remainder from the request's own seed."""
    ids = []
    for h in req.prefix:
        rng = random.Random(h)
        ids += [rng.randrange(vocab) for _ in range(BLOCK)]
    rng = random.Random(chain(req.prefix[-1] if req.prefix else 0, f"tail:{req.t!r}:{req.session}:{req.turn}"))
    return ids + [rng.randrange(vocab) for _ in range(req.prompt - len(ids))]


def _plain(t, prompt, output, tenant, session_label):
    """A request whose prompt shares nothing: its blocks are chained from its own label."""
    labels = (f"{session_label}:{i}" for i in range(prompt // BLOCK))
    return Request(t, prompt, output, tenant, tuple(_blocks(0, labels)))


def _length(rng, spec, block, which):
    if isinstance(spec, int):
        return spec
    if isinstance(spec, tuple):
        return rng.randint(*spec)
    median, sigma = MIXES[spec][which]
    return max(1, round(rng.lognormvariate(math.log(median * block / 2048), sigma)))


def lengths(n, mix, seed=1, block=2048) -> list[tuple[int, int]]:
    """n (prompt, output) pairs from a named mix, clipped so that each fits in the block."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = min(_length(rng, mix, block, 0), block * 3 // 4)
        out.append((p, min(_length(rng, mix, block, 1), block - p)))
    return out


def varying_trace(rate, seconds, prompt, output, *, seed=1, block=2048, peak=None, tenant=0):
    """Arrivals at rate(t) per second, by thinning a Poisson process of rate peak; lengths as poisson_trace's."""
    rng = random.Random(seed)
    peak = peak or max(rate(i * seconds / 1000) for i in range(1001))
    out, t = [], 0.0
    while True:
        t += rng.expovariate(peak)
        if t >= seconds:
            return out
        if rng.random() * peak <= rate(t):
            p = min(_length(rng, prompt, block, 0), block * 3 // 4)
            o = min(_length(rng, output, block, 1), block - p)
            out.append(_plain(t, p, o, tenant, f"r{seed}:{len(out)}"))


def poisson_trace(rate, seconds, prompt, output, seed=1, *, block=2048, tenant=0):
    """Poisson arrivals at a fixed rate. prompt and output: an int, an inclusive (low, high) range, or a mix name."""
    return varying_trace(lambda t: rate, seconds, prompt, output, seed=seed, block=block, peak=rate, tenant=tenant)


def bursty_trace(seconds, low, high, *, on=5.0, off=20.0, prompt="chat", output="chat", seed=1, block=2048):
    """A rate that switches between low and high, staying an exponential time of mean off at low and on at high."""
    rng = random.Random(seed + 7919)
    edges, t, state = [], 0.0, 0
    while t < seconds:
        t += rng.expovariate(1 / (off if state == 0 else on))
        state = 1 - state
        edges.append((t, state))

    def rate(x):
        s = 0
        for edge, new in edges:
            if edge > x:
                break
            s = new
        return high if s else low

    return varying_trace(rate, seconds, prompt, output, seed=seed, block=block, peak=max(low, high))


def diurnal_rate(hours, *, mean=1.0, swing=0.6, peak=14.0, weekend=0.7):
    """A rate multiplier by hour (a float or an array, from Monday 0:00): a daily cosine around mean, lower on days
    5 and 6."""
    h = np.asarray(hours, dtype=float)
    day = mean * (1 + swing * np.cos(2 * np.pi * (h - peak) / 24))
    return np.where((h // 24) % 7 >= 5, weekend * day, day)


def chat_trace(seconds, rate, *, seed=1, block=2048, systems=3, turns=3.0, think=20.0, mix="chat", tenants=1):
    """Multi-turn chat sessions. Sessions start as a Poisson process of rate rate / turns, so requests would come at
    rate per second if every session sent turns; sessions cut short by the block lower it, and describe() gives the
    rate that resulted. Each picks one of a few system prompts, shared by every session that picks it, and sends
    turns until a geometric count of mean turns ends it, or its context would pass the block. Turn k + 1 arrives an
    exponential think time of mean think after turn k and resends the whole conversation: the system prompt, every
    earlier message and reply, and a new message. Its prefix repeats turn k's full blocks."""
    rng = random.Random(seed)
    system_len = [max(BLOCK, block * f // 100 // BLOCK * BLOCK) for f in (5, 10, 20)][:systems]
    out, t, session = [], 0.0, 0
    while True:
        t += rng.expovariate(rate / turns)
        if t >= seconds:
            break
        s, tenant = rng.randrange(systems), rng.randrange(tenants)
        sys_blocks = _blocks(0, (f"sys{s}:{i}" for i in range(system_len[s] // BLOCK)))
        context, history, arrival, turn = system_len[s], list(sys_blocks), t, 0
        while arrival < seconds:
            user, reply = _length(rng, mix, block, 0), _length(rng, mix, block, 1)
            if context + user + reply > block:
                break
            prompt = context + user
            full = prompt // BLOCK
            history += _blocks(history[-1] if history else 0, (f"s{seed}:{session}:{turn}:{i}"
                                                                for i in range(len(history), full)))
            out.append(Request(arrival, prompt, reply, tenant, tuple(history[:full]), session, turn))
            context, turn = prompt + reply, turn + 1
            if rng.random() < 1 / turns:
                break
            arrival += rng.expovariate(1 / think)
        session += 1
    return sorted(out, key=lambda r: r.t)


def agent_trace(seconds, sessions, *, seed=1, block=2048, steps=8.0, tool=(1.0, 1.0), system=10):
    """Agent sessions, starting uniformly over the window: each step sends the whole context, which grows by the last
    reply and a tool result (the agent mix); the next step follows a lognormal tool latency of median tool[0] seconds
    and sigma tool[1]. A session stops after a geometric number of steps of mean steps, or at the block."""
    rng = random.Random(seed)
    sys_len = max(BLOCK, block * system // 100 // BLOCK * BLOCK)
    sys_blocks = _blocks(0, (f"agent-sys:{i}" for i in range(sys_len // BLOCK)))
    out = []
    for session in range(sessions):
        arrival, context, history, step = rng.uniform(0, seconds), sys_len, list(sys_blocks), 0
        while arrival < seconds:
            result, reply = _length(rng, "agent", block, 0), _length(rng, "agent", block, 1)
            if context + result + reply > block:
                break
            prompt = context + result
            full = prompt // BLOCK
            history += _blocks(history[-1], (f"a{seed}:{session}:{step}:{i}" for i in range(len(history), full)))
            out.append(Request(arrival, prompt, reply, 0, tuple(history[:full]), session, step))
            context, step = prompt + reply, step + 1
            if rng.random() < 1 / steps:
                break
            arrival += rng.lognormvariate(math.log(tool[0]), tool[1])
    return sorted(out, key=lambda r: r.t)


def describe(trace) -> dict:
    """Count, span, rate, length quantiles, and the share of prefix blocks an infinite cache would already hold."""
    prompts = np.array([r.prompt for r in trace])
    outputs = np.array([r.output for r in trace])
    seen, hits, total = set(), 0, 0
    for r in sorted(trace, key=lambda r: r.t):
        hits += sum(h in seen for h in r.prefix)
        total += len(r.prefix)
        seen.update(r.prefix)
    span = trace[-1].t - trace[0].t if len(trace) > 1 else 0.0
    q = (50, 90, 99)
    return {"count": len(trace), "span": span, "rate": (len(trace) - 1) / span if span else 0.0,
            "prompt": dict(zip(q, np.percentile(prompts, q).round(1), strict=True)),
            "output": dict(zip(q, np.percentile(outputs, q).round(1), strict=True)),
            "sessions": len({r.session for r in trace if r.session is not None}),
            "block_hit": hits / total if total else 0.0}
