import random
import socket
import time

from lab.engine_ctl import Engine

PORT = 30200  # the worker; its router on 30201
RESULT, REPLY = 150, 16  # tokens of each tool result, and of each reply


def turn(ids):  # one request: the time to its first token, the reply's ids, and how it ended
    with socket.create_connection(("127.0.0.1", PORT + 1)) as conn:
        start = time.perf_counter()
        conn.sendall(f"0 {REPLY} {' '.join(map(str, ids))}\n".encode())
        lines = conn.makefile()
        first = lines.readline()
        ttft = 1000 * (time.perf_counter() - start)
        rest = [first, *lines]
    reply = [int(x) for x in rest if x.strip().isdigit()]
    return ttft, reply, rest[-1].split()[0]


def loop(salted, seed=20):  # an agent's turns: the context grows by a reply and a tool result
    rng, context, out = random.Random(seed), [], []
    for k in range(20):
        context += [rng.randrange(512) for _ in range(RESULT)]
        ids = [k] + context[1:] if salted else context  # salted: a new first token each turn
        ttft, reply, end = turn(ids)
        out.append((k, len(ids), ttft, end))
        if end != "end":
            break
        context += reply
    return out


if __name__ == "__main__":
    with Engine(tier="latency", block_size=2048, port=PORT):
        cached, salted = loop(False), loop(True)
    print("turn  prompt  TTFT, cache (ms)  TTFT, first token changed (ms)")
    for (k, n, a, end), (_, _, b, _) in zip(cached, salted, strict=True):
        note = "" if end == "end" else f"   answered: {end}"
        print(f"{k:4} {n:7} {a:17.1f} {b:31.1f}{note}")
