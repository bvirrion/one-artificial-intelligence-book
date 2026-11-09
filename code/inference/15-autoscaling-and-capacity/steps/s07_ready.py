import dataclasses
import json
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from lab.base_model import BASE, base_model
from lab.export import latency_model
from lab.gpt import GPTConfig

PORT = 30150
WORKER = """
import json, socket, struct, sys
import torch
from lab.gpt import GPT, GPTConfig
model = GPT(GPTConfig(*json.loads(sys.argv[3])))
model.load_state_dict(torch.load(sys.argv[1], weights_only=True))
model.eval()
server = socket.create_server(("127.0.0.1", int(sys.argv[2])))
while True:
    conn, _ = server.accept()
    with conn, torch.no_grad():
        n = struct.unpack("<i", conn.recv(4))[0]
        ids = struct.unpack(f"<{n}i", conn.recv(4 * n, socket.MSG_WAITALL))
        logits = model(torch.tensor([ids]))[0, -1]
        logits[512:] = float("-inf")
        conn.sendall(struct.pack("<i", int(logits.argmax())))
"""


def launch(path, port, cfg=BASE):
    """A new worker process: it imports, loads the weights, then listens."""
    shape = json.dumps(dataclasses.astuple(cfg))
    return subprocess.Popen([sys.executable, "-c", WORKER, str(path), str(port), shape])


def ask(port, ids):
    """One request: the prompt's ids in, the next token out."""
    with socket.create_connection(("127.0.0.1", port)) as conn:
        conn.sendall(struct.pack(f"<i{len(ids)}i", len(ids), *ids))
        return struct.unpack("<i", conn.recv(4, socket.MSG_WAITALL))[0]


def wait_ready(port, every=0.02, timeout=60.0):
    """The readiness check: a real one-token request, retried until it is answered."""
    began = time.perf_counter()
    while True:
        try:
            ask(port, [0])
            return
        except ConnectionRefusedError:
            if time.perf_counter() - began > timeout:
                raise
            time.sleep(every)


WIDE = GPTConfig(BASE.vocab_size, 512, 8, 8, BASE.block_size)  # 27 times BASE's weights
print("model  file (MB)  launch to ready (s)  then one request (ms)   (median of 5)")
with tempfile.TemporaryDirectory() as tmp:
    models = (("BASE", BASE, base_model()[0]), ("d=512", WIDE, latency_model(WIDE)))
    for name, cfg, model in models:
        path = Path(tmp) / f"{name}.pt"
        torch.save(model.state_dict(), path)
        ready, answer = [], []
        for _ in range(5):
            began = time.perf_counter()
            worker = launch(path, PORT, cfg)
            try:
                wait_ready(PORT)
                ready.append(time.perf_counter() - began)
                began = time.perf_counter()
                ask(PORT, [330, 428, 291, 259])
                answer.append(time.perf_counter() - began)
            finally:
                worker.kill()
                worker.wait()
        print(f"{name:6} {path.stat().st_size / 1e6:9.1f} {statistics.median(ready):20.2f}"
              f" {1000 * statistics.median(answer):22.1f}")
