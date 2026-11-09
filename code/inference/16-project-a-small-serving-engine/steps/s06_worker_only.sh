# Compile the worker with fast flags, start it on port 30160 with BASE, ask once, stop it.
set -e
ENGINE=../../../.lab-cache/engine
g++ -std=c++20 -O3 -march=haswell -ffast-math -o "$ENGINE/worker" steps/s05_serve.cpp
python -m lab.export --tier base > /dev/null  # writes .lab-cache/engine/base.oaiw
"$ENGINE/worker" "$ENGINE/base.oaiw" --port 30160 > "$ENGINE/worker.log" &
WORKER=$!
trap 'kill $WORKER' EXIT  # this pid and no other, however the script ends
python - <<'PY'
import socket
import time

import torch
from lab.base_model import base_model
from lab.kv import generate_cached

for _ in range(500):  # until the port opens: the worker reads its weights first
    try:
        conn = socket.create_connection(("127.0.0.1", 30160))
        break
    except ConnectionRefusedError:
        time.sleep(0.02)
model, tok = base_model()
prompt = tok.encode("The cell is the smallest")
conn.sendall(f"1 40 {' '.join(map(str, prompt))}\n".encode())
lines = b""
while not lines.endswith(b"1 end\n"):
    lines += conn.recv(4096)
got = [int(line.split()[1]) for line in lines.decode().splitlines()[:-1]]
want = generate_cached(model, torch.tensor([prompt]), 40, temperature=0)
want = want[0, len(prompt):].tolist()
print(f"{len(got)} tokens back over the socket, equal to Python's: {got == want}")
print(repr(tok.decode(got)))
PY
cat "$ENGINE/worker.log"
"$ENGINE/worker" "$ENGINE/base.oaiw" --port 30160 || true  # a second worker on the same port
