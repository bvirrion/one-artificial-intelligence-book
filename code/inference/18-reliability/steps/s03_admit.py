import random

from lab.engine_ctl import Engine
from lab.trace import Request

PORT, SECONDS = 30180, 10.0
TARGET = 0.5  # a good request: its first token within 0.5 s


def trace(rate, seconds=SECONDS, seed=1):  # 64 prompt tokens, 200 out: about 30 a second fit
    rng, t, out = random.Random(seed), 0.0, []
    while (t := t + rng.expovariate(rate)) < seconds:
        out.append(Request(t, 64, 200, prefix=(rng.randrange(10**9),)))
    return out


def load_test(limit):  # each rate for 10 s on a fresh engine: offered, refused, good a second
    print("offered/s  refused  good/s  served: first token p50  p99")
    for rate in (10, 20, 30, 45, 60):
        with Engine(port=PORT, limit=limit) as engine:
            got = engine.replay(trace(rate), timeout=SECONDS + 60)
        served = sorted(r.first - r.arrival for r in got if not r.refused)
        good = sum(not r.refused and r.first - r.arrival <= TARGET for r in got) / SECONDS
        p50, p99 = 1000 * served[len(served) // 2], 1000 * served[int(0.99 * len(served))]
        offered, refused = len(got) / SECONDS, len(got) - len(served)
        print(f"{offered:9.1f}  {refused:7}  {good:6.1f}  {p50:21.0f}  {p99:4.0f} ms")


if __name__ == "__main__":
    load_test(limit=0)  # chapter 16's router: refuse at once when the 8 slots are taken
