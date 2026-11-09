"""Exercise 7: step 12's gateway and engine, with a user who reads nothing for 3 s through a receive buffer of 4 KiB,
and a user who reads normally, started 0.1 s later. When does each get the end of the answer?"""
import http.client
import json
import runpy
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

STEPS = Path(__file__).parents[1] / "steps"
gw = runpy.run_path(str(STEPS / "s12_idempotency.py"), run_name="exercise")
listener = socket.create_server(("127.0.0.1", gw["PORT"]))
threading.Thread(target=gw["serve"], args=(listener, gw["sse"]), daemon=True).start()
source = Path(tempfile.mkdtemp())
shutil.copy(STEPS / "s09_worker.cpp", source / "worker.cpp")
shutil.copy(STEPS / "s09_router.rs", source / "router.rs")
done, start = {}, time.perf_counter()


def user(name, pause, rcvbuf=None):
    client = http.client.HTTPConnection("127.0.0.1", gw["PORT"])
    client.connect()
    if rcvbuf:
        client.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    client.request("POST", "/v1/completions", json.dumps({"prompt": "The cat sat on the mat.",
                   "max_tokens": 100, "stream": True}))
    response = client.getresponse()
    time.sleep(pause)
    n = sum(1 for _ in gw["events"](response))
    done[name] = (n, time.perf_counter() - start)


with gw["Engine"](tier="base", port=gw["ENGINE"], source=source):
    start = time.perf_counter()
    slow = threading.Thread(target=user, args=("slow", 3.0, 4096))
    slow.start()
    time.sleep(0.1)
    user("normal", 0.0)
    slow.join()
shutil.rmtree(source)
for name, (n, t) in done.items():
    print(f"{name:6}: {n} events, the last at {t:.2f} s")
