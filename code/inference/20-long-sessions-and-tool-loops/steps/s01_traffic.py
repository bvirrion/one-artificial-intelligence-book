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


if __name__ == "__main__":
    print("kind   turns  a session  input p50    p99  out p50  in:out  reused  pause p50 >5m")
    for kind in KINDS:
        turns = sessions(kind, 1000)
        prompt = np.array([r.prompt for r in turns])
        output = np.array([r.output for r in turns])
        pauses = np.array([r.pause for r in turns if r.k > 0])
        reused = 1 - sum(r.new for r in turns) / prompt.sum()
        ratio = prompt.sum() / output.sum()
        print(f"{kind:5} {len(turns):6} {len(turns) / 1000:10.1f} {np.median(prompt):10,.0f} "
              f"{np.percentile(prompt, 99):6,.0f} {np.median(output):8,.0f} {ratio:5.0f}:1"
              f" {reused:7.1%} {np.median(pauses):8.1f} s {np.mean(pauses > 300):6.1%}")
