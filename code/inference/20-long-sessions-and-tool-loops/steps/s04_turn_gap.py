import math
import random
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


if __name__ == "__main__":
    turns = sessions("agent", 1000)
    gaps = {0: [], 1: []}
    for s in by_session(turns):
        for prev, r in zip(s[:-1], s[1:], strict=True):
            gaps[r.tool].append(r.t - prev.t)
    for tool, name in ((0, "fast tool"), (1, "slow tool")):
        g = np.array(gaps[tool])
        print(f"{name}: {len(g):6} turn gaps, p50 {np.median(g):6.1f} s,"
              f" p99 {np.percentile(g, 99):6.0f} s,"
              f" past the 5-minute TTL {np.mean(g > TTL):6.1%}")
    s = max(by_session(turns), key=len)  # the longest session: a turn's cost, hit or missed
    print(f"the longest session, {len(s)} turns, its bill in uncached input tokens:")
    for r, (cost, hit) in list(zip(s, bill(s), strict=True))[16::16]:
        miss = READ * KINDS["agent"]["system"] + WRITE * (r.prompt - KINDS["agent"]["system"])
        print(f"  turn {r.k:2}: prompt {r.prompt:6,}, {'hit ' if hit else 'miss'}"
              f" {cost:7,.0f}"
              f"   a miss would cost {miss:7,.0f}")
