import socket
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from lab.base_model import base_model

PORT = 30150
WORKER = """
import socket, struct, sys
import torch
from lab.base_model import BASE
from lab.gpt import GPT
model = GPT(BASE)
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


def launch(path, port):
    """A new worker process: it imports, loads the weights, then listens."""
    return subprocess.Popen([sys.executable, "-c", WORKER, str(path), str(port)])


def ask(port, ids):
    """One request: the prompt's ids in, the next token out."""
    with socket.create_connection(("127.0.0.1", port)) as conn:
        conn.sendall(struct.pack(f"<i{len(ids)}i", len(ids), *ids))
        return struct.unpack("<i", conn.recv(4, socket.MSG_WAITALL))[0]


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "base.pt"
    torch.save(base_model()[0].state_dict(), path)
    worker = launch(path, PORT)
    try:
        print("worker started; the router sends it a request at once")
        print("next token:", ask(PORT, [330, 428, 291, 259]))
    finally:
        worker.kill()
        worker.wait()
