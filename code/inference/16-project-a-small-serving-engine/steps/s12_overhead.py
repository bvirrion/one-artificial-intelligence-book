import os
import socket
import time

import numpy as np
from lab.engine_ctl import Engine
from lab.trace import Request, chat_trace, prompt_tokens

ONE = Request(0.0, 16, 1000, prefix=(501,))  # 16 made-up prompt tokens, 1000 out


def stream(port, head):  # one request to a port: (read time, worker's send time) per token
    conn = socket.create_connection(("127.0.0.1", port))
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.sendall(f"{head} {ONE.output} {' '.join(map(str, prompt_tokens(ONE)))}\n".encode())
    got = []
    for line in conn.makefile():
        if line.split()[-1] == "end":
            return np.array(got)
        got.append((time.perf_counter(), float(line.split()[-1])))


with Engine(stamps=True) as engine:
    before = engine.stats()
    direct = stream(engine.port, "1")  # the worker's protocol: an id first
    after = engine.stats()
    routed = stream(engine.router_port, "0")  # the router's: a tenant first
    compute = (after["seconds"] - before["seconds"]) / (after["steps"] - before["steps"])
    period = (direct[-1, 0] - direct[0, 0]) / (len(direct) - 1)  # the mean, as the compute's
    hop, via = (np.median(s[:, 0] - s[:, 1]) for s in (direct, routed))
    print(f"one stream: a token every {1000 * period:.3f} ms; the step's compute "
          f"{1000 * compute:.3f} ms, the worker's loop and send "
          f"{1000 * (period - compute):.3f} ms")
    print(f"from the worker's send to our read: {1000 * hop:.3f} ms direct, "
          f"{1000 * via:.3f} ms "
          f"through the router, which adds {1000 * (via - hop):.3f} ms")
cores = sorted(os.sched_getaffinity(0))
for name, mine in (("its own cores", set(cores[1:])), ("the worker's core", {cores[0]})):
    with Engine(stamps=True) as engine:  # a fresh engine each time: an empty prefix cache
        os.sched_setaffinity(engine.procs[0].pid, {cores[0]})
        os.sched_setaffinity(0, mine)  # this process: the load generator
        rec = [r for r in engine.replay(chat_trace(20.0, 6.0, seed=5)) if not r.refused]
    os.sched_setaffinity(0, set(cores))
    late = 1000 * np.array([r.start - r.arrival for r in rec])
    lag = 1000 * np.concatenate([np.array(r.times) - np.array(r.stamps) for r in rec])
    print(f"client on {name:17}: sends late by p50 {np.median(late):.2f} ms, "
          f"p99 {np.percentile(late, 99):.2f}; reads a token after its send by "
          f"p50 {np.median(lag):.2f}, p99 {np.percentile(lag, 99):.2f}")
