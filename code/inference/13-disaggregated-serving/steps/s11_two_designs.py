import multiprocessing as mp
import socket
import struct
import time

import numpy as np
import torch
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, Record
from lab.trace import poisson_trace, prompt_tokens

model, tok = base_model()
SECONDS, SLOTS, PORT = 40.0, 8, 30134
HEAD = struct.Struct("<iiid")  # request, prompt tokens, first token, when the client got it
chats = poisson_trace(16.0, SECONDS, prompt=(8, 16), output=(64, 96), seed=1, block=128)
documents = poisson_trace(32.0, SECONDS, prompt=112, output=(4, 8), seed=2, block=128,
                          tenant=1)
TRACE = sorted(chats + documents, key=lambda r: r.t)
L, H, D = model.cfg.layers, model.cfg.heads, model.cfg.head_d


def prefill_worker(start):
    """Every prompt in arrival order: its first token to the client, its keys and values to
    the decode worker."""
    engine = PyEngine(model, 1, Continuous())
    sock = socket.create_connection(("127.0.0.1", PORT))
    for i, r in enumerate(TRACE):
        time.sleep(max(0.0, start + r.t - time.time()))
        first, n = engine.prefill(0, prompt_tokens(r)), r.prompt
        kv = torch.stack([engine.keys[:, 0, :, :n], engine.values[:, 0, :, :n]])
        sock.sendall(HEAD.pack(i, n, first, time.time() - start) + kv.numpy().tobytes())


def arrivals(conn, buffer):
    """The whole messages the socket holds now: (request, first token, its time, the KV)."""
    try:
        buffer += conn.recv(1 << 22)
    except BlockingIOError:
        pass
    while len(buffer) >= HEAD.size:
        i, n, first, sent = HEAD.unpack_from(buffer)
        end = HEAD.size + 2 * L * H * n * D * 4
        if len(buffer) < end:
            break
        kv = torch.frombuffer(buffer[HEAD.size:end], dtype=torch.float32).clone()
        del buffer[:end]
        yield i, first, sent, kv.view(2, L, H, n, D)


def decode_worker(server, start):
    """Continuous batching over SLOTS slots, which the arriving keys and values fill."""
    engine, buffer = PyEngine(model, SLOTS, Continuous()), bytearray()
    conn, _ = server.accept()
    conn.setblocking(False)
    running, last, free, done, waiting = {}, {}, list(range(SLOTS)), {}, []
    while len(done) < len(TRACE):
        waiting.extend(arrivals(conn, buffer))  # in host memory until a slot frees
        while waiting and free:
            i, first, sent, kv = waiting.pop(0)
            slot, n, r = free.pop(), kv.shape[3], TRACE[i]
            engine.keys[:, slot, :, :n], engine.values[:, slot, :, :n] = kv[0], kv[1]
            engine.position[slot], last[slot] = n, first
            running[slot] = Record(i, r.t, first=sent, output=r.output, tenant=r.tenant,
                                   times=[sent])
        if not running:
            time.sleep(0.0002)
            continue
        busy = list(running)
        for s, token in zip(busy, engine.decode(busy, [last[s] for s in busy]), strict=True):
            last[s] = token
            running[s].times.append(time.time() - start)
        for s in [s for s in busy if len(running[s].times) >= running[s].output]:
            rec = running.pop(s)
            done[rec.index] = rec
            free.append(s)
    return [done[i] for i in range(len(TRACE))]


def split():
    server = socket.create_server(("127.0.0.1", PORT))
    start = time.time() + 1.0  # both workers count from here
    mp.Process(target=prefill_worker, args=(start,), daemon=True).start()
    return decode_worker(server, start)


def colocated():
    """Two engines of SLOTS / 2 slots, one a process, each serving every other request."""
    def serve(half, out=None):
        records = PyEngine(model, SLOTS // 2, Continuous()).run(TRACE[half::2])
        return out.send(records) if out else records

    mine, theirs = mp.Pipe()
    mp.Process(target=serve, args=(1, theirs), daemon=True).start()
    return serve(0) + mine.recv()


print("two processes, 8 slots   chat ITL p50    p99   chat TTFT p90   documents' (ms)")
for name, design in [("co-located, 2 engines", colocated), ("split, prefill + decode", split)]:
    records = design()
    itl = 1000 * np.concatenate([np.diff(r.times) for r in records if r.tenant == 0])
    ttft = [1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == t], 90)
            for t in (0, 1)]
    print(f"{name:24} {np.percentile(itl, 50):12.2f} {np.percentile(itl, 99):6.2f}"
          f" {ttft[0]:15.1f} {ttft[1]:17.1f}")
