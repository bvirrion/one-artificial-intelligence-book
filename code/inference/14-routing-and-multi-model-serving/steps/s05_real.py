import multiprocessing as mp
import sys
import time

import numpy as np
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace, prompt_tokens

model, tok = base_model()
SLOTS, SECONDS, RATE = 4, 30.0, float(sys.argv[1]) if len(sys.argv) > 1 else 48.0
short = poisson_trace(0.8 * RATE, SECONDS, prompt=(8, 16), output=(8, 16), seed=1, block=128)
long = poisson_trace(0.2 * RATE, SECONDS, prompt=(8, 16), output=(96, 112), seed=2, block=128)
TRACE = sorted(short + long, key=lambda r: r.t)  # four short answers to one long one


def worker(link, start):
    """Continuous batching over SLOTS slots. Request numbers come in by link while a slot is
    free (the rest wait in the pipe); each finished request goes back: (number, its times)."""
    engine, free, running, last = PyEngine(model, SLOTS, Continuous()), [0, 1, 2, 3], {}, {}
    closing = False
    engine.decode([0], [engine.prefill(0, [1, 2, 3])])  # warm: the first calls are slow
    while running or not closing:
        while free and not closing and link.poll(0 if running else 0.001):
            i = link.recv()
            if i is None:
                closing = True
                break
            slot = free.pop()
            last[slot] = engine.prefill(slot, prompt_tokens(TRACE[i]))
            running[slot] = (i, [time.time() - start])
        if running:
            busy = list(running)
            tokens = engine.decode(busy, [last[s] for s in busy])
            for s, token in zip(busy, tokens, strict=True):
                last[s] = token
                running[s][1].append(time.time() - start)
            for s in [s for s in busy if len(running[s][1]) >= TRACE[running[s][0]].output]:
                link.send(running.pop(s))
                free.append(s)


def serve(choose):
    """The router: each request at its time to the worker choose(number, held) names, where
    held counts the requests sent to each worker and not yet back."""
    start, held, times, stall = time.time() + 2.0, [0, 0], {}, 0.0
    links = [mp.Pipe() for _ in range(2)]
    for _, theirs in links:
        mp.Process(target=worker, args=(theirs, start), daemon=True).start()

    def collect():
        for k, (mine, _) in enumerate(links):
            while mine.poll():
                i, stamps = mine.recv()
                times[i], held[k] = stamps, held[k] - 1

    for i, r in enumerate(TRACE):
        while (tick := time.time()) < start + r.t:
            collect()
            time.sleep(0.0002)
            stall = max(stall, time.time() - tick)  # the longest the router's loop stopped
        collect()
        k = choose(i, held)
        links[k][0].send(i)
        held[k] += 1
    for mine, _ in links:
        mine.send(None)
    while sum(held):
        collect()
        time.sleep(0.001)
    ttft = [times[i][0] - r.t for i, r in enumerate(TRACE)]
    return [*np.percentile(ttft, (50, 90, 99)) * 1000, stall * 1000]


print(f"two workers of {SLOTS} slots, {len(TRACE)} requests in {SECONDS:.0f} s   TTFT (ms)")
print("router                   p50      p90      p99   longest stop of the router (ms)")
for name, choose in [("round robin", lambda i, held: i % 2),
                     ("less loaded of the two", lambda i, held: held.index(min(held)))]:
    p50, p90, p99, stall = serve(choose)
    print(f"{name:22} {p50:5.1f} {p90:8.1f} {p99:8.1f} {stall:12.0f}")
