"""Measured data for chapter 16's three charts: TTFT and ITL against the offered rate for the engine and PyEngine;
a token's journey at 1, 4 and 8 streams, from the start of its step to the client's read; and tokens a second
and requests held over the replay of s10. Not run by tools/figdata.sh: its digits depend on the machine and on
its load. About ten minutes."""
import platform
import socket
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from lab.base_model import BASE
from lab.engine_ctl import Engine
from lab.export import latency_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, latency_report
from lab.trace import Request, chat_trace, prompt_tokens

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
MODEL = latency_model(replace(BASE, block_size=2048))


def row(records):  # met: the share of all requests within both targets, a refusal counting as a miss
    served = [r for r in records if not getattr(r, "refused", None)]
    r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
    return (len(records) / 20, f"{len(records) / 20:.3f},{1000 * r['ttft'][50]:.2f},{1000 * r['ttft'][99]:.2f},"
            f"{1000 * r['itl'][50]:.3f},{1000 * r['itl'][99]:.3f},{r['met'] * len(served) / len(records):.3f},"
            f"{1 - len(served) / len(records):.3f}\n")


def rates():
    head = "offered,ttft50_ms,ttft99_ms,itl50_ms,itl99_ms,met,refused\n"
    rows = []
    for rate in (2, 4, 6, 8, 10, 12, 14):  # a fresh engine for each rate: an empty prefix cache
        with Engine() as engine:
            rows.append(row(engine.replay(chat_trace(20.0, rate, seed=10), timeout=120)))
    (OUT / "measured_rates_engine.csv").write_text(head + "".join(r for _, r in sorted(rows)))
    rows = [row(PyEngine(MODEL, 8, Continuous()).run(chat_trace(20.0, rate, seed=10))) for rate in (2, 4, 6, 8, 10)]
    (OUT / "measured_rates_python.csv").write_text(head + "".join(r for _, r in sorted(rows)))


def streams(port, head, n):  # n requests at once straight to a port: (read time, worker's send time) per token
    got = [None] * n

    def one(k):
        req = Request(0.0, 16, 600, prefix=(900 + k,))
        conn = socket.create_connection(("127.0.0.1", port))
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.sendall(f"{head if head else k + 1} {req.output} {' '.join(map(str, prompt_tokens(req)))}\n".encode())
        lines = []
        for line in conn.makefile():
            if line.split()[-1] == "end":
                break
            lines.append((time.perf_counter(), float(line.split()[-1])))
        got[k] = np.array(lines)

    threads = [threading.Thread(target=one, args=(k,)) for k in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return got


def journey():
    out = "streams,compute_ms,loop_ms,socket_ms,router_ms\n"
    with Engine(stamps=True) as engine:
        for n in (1, 4, 8):
            before = engine.stats()
            direct = streams(engine.port, None, n)
            after = engine.stats()
            routed = streams(engine.router_port, "0", n)
            step = (after["seconds"] - before["seconds"]) / (after["steps"] - before["steps"])
            period = np.mean([(s[-1, 0] - s[0, 0]) / (len(s) - 1) for s in direct])
            hop = np.median(np.concatenate([s[:, 0] - s[:, 1] for s in direct]))
            via = np.median(np.concatenate([s[:, 0] - s[:, 1] for s in routed]))
            out += f"{n},{1000 * step:.4f},{1000 * (period - step):.4f},{1000 * hop:.4f},{1000 * (via - hop):.4f}\n"
    (OUT / "measured_journey.csv").write_text(out)


def timeline():
    seen, stop = [], threading.Event()
    with Engine() as engine:
        def poll():
            while not stop.is_set():
                s = engine.stats()
                seen.append((time.perf_counter(), s["tokens"], s["running"] + s["waiting"]))
                time.sleep(0.5)

        start = time.perf_counter()
        thread = threading.Thread(target=poll)
        thread.start()
        engine.replay(chat_trace(40.0, 4.0, seed=3))  # the trace of s10
        stop.set()
        thread.join()
    out = "t,tokens_per_s,held\n"
    for (t0, k0, _), (t1, k1, held) in zip(seen, seen[1:], strict=False):
        out += f"{t1 - start:.2f},{(k1 - k0) / (t1 - t0):.1f},{held:.0f}\n"
    (OUT / "measured_replay.csv").write_text(out)


def main(parts=("rates", "journey", "timeline")):
    OUT.mkdir(parents=True, exist_ok=True)
    for part in parts:
        globals()[part]()
    (OUT / "measured_engine.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; worker one thread, router and load generator "
        f"on other cores; slots 8, admission limit 0, block 2048, LATENCY; {time.strftime('%Y-%m-%d')}\n")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("rates", "journey", "timeline"))
