import socket
from dataclasses import replace

import torch
from lab.base_model import BASE
from lab.export import latency_model, to_bytes
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.loadgen import replay
from lab.servesim import latency_report
from lab.trace import Request, chat_trace, prompt_tokens

WORKER, ROUTER = 30160, 30161
RATE, SECONDS = 4.0, 30.0  # the rate we promise, as chat_trace's parameter, for 30 seconds
TTFT, ITL, MET = 0.5, 0.020, 0.95  # chapter 9's targets, met by 95 % of the requests
BURST, REFUSE = 10.0, 0.05  # then 10 x the rate for 10 s: refusals within 50 ms
LATE = 0.050  # an open-loop client sends each request within 50 ms of its time
TIE = 1e-3  # a token may differ where Python's two best logits are this close
MUTANTS = ("position off by one", "leaked block", "unchained hash", "closed-loop client",
           "no admission limit", "swapped weights", "stale file")
MODEL = latency_model(replace(BASE, block_size=2048))


def planted():  # what generated traces never send: a prompt that starts with another's
    a, b, c, d = 11, 12, 13, 14  # second block, and one prompt twice (block ids from hashes)
    return [Request(1.0, 32, 40, prefix=(a, b)), Request(2.0, 32, 40, prefix=(b, c)),
            Request(3.0, 48, 40, prefix=(a, b, d)), Request(5.0, 48, 40, prefix=(a, b, d))]


def load():
    steady = sorted(chat_trace(SECONDS, RATE, seed=1) + planted(), key=lambda r: r.t)
    burst = [replace(r, t=r.t + SECONDS + 5) for r in chat_trace(10.0, BURST * RATE, seed=2)]
    return steady, burst


@torch.no_grad()
def reference(req):  # Python's greedy tokens, and the gap between its two best logits at each
    cache, out, gaps = KVCache(MODEL.cfg), [], []
    logits = forward_cached(MODEL, torch.tensor([prompt_tokens(req)]), cache)[0, -1]
    while True:
        logits[list(SPECIALS)] = float("-inf")
        top = logits.topk(2)
        out.append(int(top.indices[0]))
        gaps.append(float(top.values[0] - top.values[1]))
        if len(out) == req.output:
            return out, gaps
        logits = forward_cached(MODEL, torch.tensor([out[-1:]]), cache)[0, -1]


def same(tokens, ref):  # equal, or first different where Python itself nearly tied
    out, gaps = ref
    k = next((i for i, (a, b) in enumerate(zip(tokens, out, strict=False)) if a != b), None)
    return len(tokens) == len(out) and (k is None or gaps[k] < TIE)


def stats():  # the worker's counters, asked on its own port
    with socket.create_connection(("127.0.0.1", WORKER)) as conn:
        conn.sendall(b"stats\n")
        words = conn.recv(4096).decode().split()[1:]
    return dict(zip(words[::2], words[1::2], strict=True))


def accept(replay=replay, refs=None):  # every check by name, and what it saw
    steady, burst = load()
    got = replay(steady + burst, "127.0.0.1", ROUTER, timeout=SECONDS + 45)
    first, then, s = got[:len(steady)], got[len(steady):], stats()
    refs = refs or {i: reference(r) for i, r in enumerate(steady + burst) if got[i].tokens}
    served = [r for r in then if not r.refused]
    checks = {"digest": s["model"] == to_bytes(MODEL)[-32:].hex()[:12],
              "parity": all(same(r.tokens, refs[r.index]) for r in got if r.tokens),
              "rate": all(not r.refused for r in first)
              and latency_report(first, ttft_slo=TTFT, itl_slo=ITL)["met"] >= MET,
              "open loop": max(r.start - r.arrival for r in got) <= LATE,
              "burst": all(r.done - r.start <= REFUSE for r in then if r.refused)
              and latency_report(served, ttft_slo=TTFT, itl_slo=ITL)["met"] >= MET,
              "blocks": int(s["free"]) + int(s["cached"]) == int(s["total"])
              and s["running"] == "0"}
    return checks, got, refs


if __name__ == "__main__":
    steady, burst = load()
    print(f"{len(steady)} requests at the promised rate, then {len(burst)} in a burst; "
          f"{len(MUTANTS)} mutants")
    accept()
