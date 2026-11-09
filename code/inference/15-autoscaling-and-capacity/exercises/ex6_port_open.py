"""Exercise 6: a worker that listens before it loads, and a readiness check that only opens a connection."""
import socket
import statistics
import tempfile
import time
from pathlib import Path

import torch
from _sim import load

PORT = 30151
EARLY = ('model = GPT(GPTConfig(*json.loads(sys.argv[3])))\n',
         'server = socket.create_server(("127.0.0.1", int(sys.argv[2])))\n'
         'model = GPT(GPTConfig(*json.loads(sys.argv[3])))\n')
LATE = ('model.eval()\nserver = socket.create_server(("127.0.0.1", int(sys.argv[2])))\n', 'model.eval()\n')
PROBE = ('        n = struct.unpack("<i", conn.recv(4))[0]\n',  # a probe that sends nothing is skipped
         '        head = conn.recv(4)\n        if not head:\n            continue\n'
         '        n = struct.unpack("<i", head)[0]\n')
ns = load("s07_ready.py", "\n\nWIDE = ", replace=[EARLY, LATE, PROBE])


def port_open(port, every=0.02):
    """The check many health probes make: can a connection be opened?"""
    while True:
        try:
            socket.create_connection(("127.0.0.1", port)).close()
            return
        except ConnectionRefusedError:
            time.sleep(every)


WIDE = ns["GPTConfig"](528, 512, 8, 8, 128)
print("model  port open (s)  first answer (s)   (medians of 5)")
with tempfile.TemporaryDirectory() as tmp:
    for name, cfg, model in (("BASE", ns["BASE"], ns["base_model"]()[0]),
                             ("d=512", WIDE, ns["latency_model"](WIDE))):
        path = Path(tmp) / f"{name}.pt"
        torch.save(model.state_dict(), path)
        said, answered = [], []
        for _ in range(5):
            began = time.perf_counter()
            worker = ns["launch"](path, PORT, cfg)
            try:
                port_open(PORT)
                said.append(time.perf_counter() - began)
                ns["ask"](PORT, [330, 428, 291, 259])
                answered.append(time.perf_counter() - began)
            finally:
                worker.kill()
                worker.wait()
        print(f"{name:6} {statistics.median(said):13.2f} {statistics.median(answered):17.2f}")
