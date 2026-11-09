"""Exercise 8: step 9's engine with one slot. Four users ask for 100 tokens each; B, behind them in the router's
queue, leaves after 0.01 s. What does B receive, and what does the worker compute?"""
import shutil
import socket
import tempfile
import time
from pathlib import Path

from lab.chat import load_tokenizer
from lab.engine_ctl import Engine

STEPS, TOK = Path(__file__).parents[1] / "steps", load_tokenizer()
source = Path(tempfile.mkdtemp())
shutil.copy(STEPS / "s09_worker.cpp", source / "worker.cpp")
shutil.copy(STEPS / "s09_router.rs", source / "router.rs")
line = f"0 100 {' '.join(map(str, TOK.encode('The cat sat on the mat.')))}\n".encode()
with Engine(tier="base", port=30190, source=source, slots=1, limit=100) as engine:
    before = engine.stats()["tokens"]
    ahead = [socket.create_connection(("127.0.0.1", 30191)) for _ in range(4)]
    for a in ahead:
        a.sendall(line)
    b = socket.create_connection(("127.0.0.1", 30191))
    b.sendall(line)
    time.sleep(0.01)
    b.shutdown(socket.SHUT_WR)  # B leaves: its end of input reaches the router
    got_b = b.makefile().read()
    while engine.stats()["running"] or engine.stats()["waiting"]:
        time.sleep(0.01)
    computed = engine.stats()["tokens"] - before
    for s in [*ahead, b]:
        s.close()
shutil.rmtree(source)
print(f"B received {got_b!r}; the worker computed {computed:.0f} tokens in all")
