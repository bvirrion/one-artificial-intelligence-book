import socket
import time

import numpy as np
from lab.engine_ctl import Engine
from lab.trace import Request, prompt_tokens

REQUEST = Request(0.0, 200, 100, prefix=tuple(range(1, 13)))  # 200 made-up tokens, 100 out
with Engine() as engine:  # LATENCY, block 2048: worker on 30160, router on 30161
    began = time.perf_counter()
    conn = socket.create_connection(("127.0.0.1", engine.router_port))
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    connected = time.perf_counter()
    ids = ' '.join(map(str, prompt_tokens(REQUEST)))
    conn.sendall(f"0 {REQUEST.output} {ids}\n".encode())
    sent, data, stamps = time.perf_counter(), b"", []
    while not data.endswith(b"end\n"):
        chunk = conn.recv(1 << 16)
        stamps += [time.perf_counter()] * chunk.count(b"\n")
        data += chunk
    stats = engine.stats()
lines = data.decode().split()
gaps = 1000 * np.diff(stamps[:-1])
print(f"the first lines: {lines[:4]}; {len(lines) - 1} tokens, then {lines[-1]!r}")
print(f"connected in {1000 * (connected - began):.2f} ms; first token "
      f"{1000 * (stamps[0] - sent):.1f} ms after sending; gaps p50 {np.median(gaps):.2f} ms, "
      f"p99 {np.percentile(gaps, 99):.2f} ms")
print(f"the worker: {stats['steps']:.0f} steps, {1000 * stats['seconds']:.1f} ms of compute "
      "in all")
