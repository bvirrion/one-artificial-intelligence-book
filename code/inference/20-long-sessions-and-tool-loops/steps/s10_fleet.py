import math
import random
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

WINDOW = 65_536  # the model's context: a session ends before it would pass it
KINDS = {  # made up, with round parameters, fitted to nothing
    "chat": {"system": 500, "new": (100, 1.0), "output": (300, 0.7), "turns": 4,
             "pause": [(1.0, 30.0, 1.0)]},  # (share, median s, sigma): a user reads and types
    "agent": {"system": 3000, "new": (400, 1.2), "output": (60, 0.6), "turns": 20,
              "pause": [(0.9, 2.0, 1.0), (0.1, 240.0, 0.8)]},  # a fast tool, and a slow one
}


@dataclass(frozen=True)
class Turn:
    session: int
    k: int  # the turn's number in its session, from 0
    t: float  # its arrival, in seconds
    prompt: int  # input tokens: the whole context so far and the new message or tool result
    new: int  # the tokens of the prompt that the previous turn did not send
    output: int
    pause: float  # the tool's or the user's time before this turn (0 for the first)
    tool: int = 0  # which part of the pause mixture it came from: 1 is the agent's slow tool


def draw(rng, median, sigma):
    return max(1, round(rng.lognormvariate(math.log(median), sigma)))


def pause(rng, mixture):  # pick a part of the mixture by its share, then its lognormal time
    u = rng.random()
    for part, (share, median, sigma) in enumerate(mixture):
        if u < share:
            return part, rng.lognormvariate(math.log(median), sigma)
        u -= share
    raise ValueError("the shares do not add up to 1")


def sessions(kind, n, seed=20):
    """n sessions of one kind: each turn resends the whole context, last answer included."""
    p, rng, out = KINDS[kind], random.Random(seed), []
    for s in range(n):
        t, context, k, wait, tool = rng.uniform(0, 3600), p["system"], 0, 0.0, 0
        while True:
            new, output = draw(rng, *p["new"]), draw(rng, *p["output"])
            if context + new + output > WINDOW:
                break
            fresh = new + (p["system"] if k == 0 else 0)  # a first turn also sends the system
            out.append(Turn(s, k, t, context + new, fresh, output, wait, tool))
            context, k = context + new + output, k + 1
            if rng.random() < 1 / p["turns"]:
                break
            tool, wait = pause(rng, p["pause"])
            t += output / 50 + wait  # the model writes 50 tokens a second, then the pause
    return out


def by_session(turns):
    out = {}
    for r in turns:
        out.setdefault(r.session, []).append(r)
    return list(out.values())


READ, WRITE, TTL = 0.1, 1.25, 300  # a read and a write, per uncached input token; 5 minutes


def bill(session, ttl=TTL, write=WRITE, read=READ, system=None):
    """Each turn's input bill and whether its context was still cached. The system prompt is
    shared by every session and always cached; the rest lives ttl seconds after each use."""
    system = KINDS["agent"]["system"] if system is None else system
    out = []
    before = [None, *session[:-1]]  # the turn before each turn
    for prev, r in zip(before, session, strict=True):
        hit = prev is not None and r.t - prev.t <= ttl
        cached = prev.prompt if hit else system
        out.append((read * cached + write * (r.prompt - cached), hit))
    return out


def later(turns, ttl=TTL):  # every turn after the first, with its bill and whether it hit
    return [(r, cost, hit) for s in by_session(turns)
            for r, (cost, hit) in zip(s, bill(s, ttl), strict=True) if r.k]


def keep_warm(session, every=270, limit=math.inf):
    """Pay the misses, but while waiting send a one-token request every `every` seconds, up to
    limit times: each reads the whole context, and keeps it cached TTL seconds more."""
    out = []
    before = [None, *session[:-1]]
    for (cost, hit), prev, r in zip(bill(session), before, session, strict=True):
        if prev is not None and not hit:
            refreshes = min(limit, (r.t - prev.t) // every)
            if r.t - prev.t <= refreshes * every + TTL:  # still cached: a read, not a write
                cost, hit = READ * r.prompt + (WRITE - READ) * (r.prompt - prev.prompt), True
            cost += refreshes * READ * prev.prompt
        out.append((cost, hit))
    return out


OUTPUT, SUMMARY = 5.0, 2000  # an output token's price, assumed; the summary's length


def compact(session, limit):
    """Before a turn whose prompt would pass limit, a call summarises the context so far, read
    from the cache, into SUMMARY tokens; the next prompt is the system prompt, the summary and
    the new tokens, and only the system prompt is cached."""
    system, removed, out, prev = KINDS["agent"]["system"], 0, [], None
    for r in session:
        p = r.prompt - removed
        if p > limit:
            context = p - r.new
            out.append(READ * context + OUTPUT * SUMMARY)  # the summarising call
            removed += context - system - SUMMARY
            out.append(READ * system + WRITE * (r.prompt - removed - system))  # a miss
        else:
            hit = prev is not None and r.t - prev[0].t <= TTL
            cached = prev[1] if hit else system
            out.append(READ * cached + WRITE * (p - cached))
        prev = (r, r.prompt - removed)
    return out


def lru_hits(turns, capacity):
    """Self-hosted, no TTL: each session's last prompt in an LRU cache of capacity tokens.
    The share of all prompt tokens found there, the shared system prompt left out."""
    held, size, found, total = OrderedDict(), 0, 0, 0
    for r in sorted(turns, key=lambda r: r.t):
        got = held.pop(r.session, 0)
        size, found, total = size - got, found + got, total + r.prompt
        held[r.session], size = r.prompt, size + r.prompt  # this prompt is now cached
        while size > capacity:
            size -= held.popitem(last=False)[1]  # the least recently used session goes
    return found / total


if __name__ == "__main__":
    traffic = {kind: sessions(kind, 1000) for kind in KINDS}
    print("cache (tokens)    GiB, 6.7B    chat    agent")
    for capacity in (125_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000):
        hits = np.array([lru_hits(turns, capacity) for turns in traffic.values()])
        gib = capacity * 2**19 / 2**30  # half a MiB of keys and values a token
        print(f"{capacity:14,} {gib:12,.0f} {hits[0]:7.1%} {hits[1]:8.1%}")
