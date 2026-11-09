import os
import random
import signal
import threading
import time

from lab.engine_ctl import Engine
from lab.trace import Request

PORT, RATE, SECONDS = 30180, 24.0, 40.0  # 80 % of the 30 a second the engine can take
GIVE_UP, STALL = 1.0, (10.0, 13.0)  # a client waits 1 s for an answer; the worker stops 3 s


def trace(seed=1):
    rng, t, out = random.Random(seed), 0.0, []
    while (t := t + rng.expovariate(RATE)) < SECONDS:
        out.append(Request(t, 64, 200, prefix=(rng.randrange(10**9),)))
    return out


def stall(pid):  # the worker process is stopped by a signal, then let go
    time.sleep(STALL[0])
    os.kill(pid, signal.SIGSTOP)
    time.sleep(STALL[1] - STALL[0])
    os.kill(pid, signal.SIGCONT)


for retries in (0, 3):
    with Engine(port=PORT, limit=100_000) as engine:
        stopper = threading.Thread(target=stall, args=(engine.procs[0].pid,))
        stopper.start()
        got = engine.replay(trace(), timeout=SECONDS + 30, give_up=GIVE_UP, retries=retries)
        stopper.join()
    print(f"clients that retry {retries} times: {sum(r.attempts for r in got)} attempts "
          f"for {len(got)} requests")
    for w in range(0, int(SECONDS), 8):
        mine = [r for r in got if w <= r.arrival < w + 8]
        good = sum(not r.refused and r.done - r.arrival <= 2.0 for r in mine)
        print(f"  {w:2}-{w + 8:2} s: {sum(r.attempts for r in mine) / 8:5.1f} attempts/s, "
              f"{good / 8:4.1f} answered within 2 s/s")
