import random
import threading
import time

from lab.base_model import base_model
from lab.engine_ctl import Engine
from lab.loadgen import replay
from lab.trace import Request

PORTS = (30170, 30172)  # two engines, each a worker on its port and a router on the next
V1, V2 = base_model("small")[0], base_model("base")[0]  # SMALL serves; BASE replaces it
SECONDS, RATE = 24.0, 20.0
LOAD = 2.0  # seconds to load a model before it answers: a stand-in for a large one's minutes


def trace(seed=1):  # short requests that fit SMALL's block of 64: 24 prompt tokens, 24 out
    rng, t, out = random.Random(seed), 0.0, []
    while (t := t + rng.expovariate(RATE)) < SECONDS:
        out.append(Request(t, 24, 24, prefix=(rng.randrange(10**9),)))
    return out


class Fleet:  # the engines, which version each runs, and where each request went
    def __init__(self):
        self.engines = [Engine(model=V1, port=p).__enter__() for p in PORTS]
        self.versions, self.active, self.went, self.log = ["v1", "v1"], [0, 1], {}, []
        self.start = time.perf_counter()

    def note(self, what):
        self.log.append(f"{time.perf_counter() - self.start:5.1f} s  {what}")

    def stop(self, k):
        self.engines[k].__exit__()
        self.note(f"engine {k} stopped")

    def begin(self, k, model, version):
        time.sleep(LOAD)
        self.engines[k] = Engine(model=model, port=PORTS[k]).__enter__()
        self.versions[k] = version
        self.note(f"engine {k} serves {version}")

    def port(self, i):  # the load generator asks where to send request i: round robin
        k = self.active[i % len(self.active)]
        self.went[i] = (k, self.versions[k])
        return PORTS[k] + 1


def all_at_once(fleet):
    time.sleep(10.0)
    fleet.stop(0), fleet.stop(1)
    fleet.begin(0, V2, "v2"), fleet.begin(1, V2, "v2")


def drained(fleet, k):  # stop sending to engine k, and wait until it holds nothing
    fleet.active = [j for j in fleet.active if j != k]
    fleet.note(f"engine {k} gets no new requests")
    while (s := fleet.engines[k].stats())["running"] + s["waiting"] > 0:
        time.sleep(0.05)
    time.sleep(0.5)  # the router's last tokens on their way to the clients


def rolling(fleet):  # one engine at a time: drain, swap, wait until it answers, put it back
    time.sleep(6.0)
    for k in (0, 1):
        drained(fleet, k)
        fleet.stop(k)
        fleet.begin(k, V2, "v2")
        fleet.active = sorted(fleet.active + [k])
        time.sleep(3.0)


def run(plan):
    fleet = Fleet()
    worker = threading.Thread(target=plan, args=(fleet,))
    fleet.start = time.perf_counter()
    worker.start()
    got = replay(trace(), "127.0.0.1", fleet.port, timeout=SECONDS + 20)
    worker.join()
    for e in fleet.engines:
        e.__exit__()
    print("\n".join(fleet.log))
    lost = [r for r in got if r.refused in ("unreachable", "cut")]
    print(f"{len(got)} requests: served {sum(not r.refused for r in got)}, lost {len(lost)} "
          f"({sum(r.refused == 'unreachable' for r in lost)} could not connect, "
          f"{sum(r.refused == 'cut' for r in lost)} cut mid-answer)")
    if lost:
        print(f"lost between {min(r.arrival for r in lost):.1f} s and "
              f"{max(r.arrival for r in lost):.1f} s")
    return got, fleet


if __name__ == "__main__":
    got, fleet = run(rolling)
    v2 = sum(fleet.went[r.index][1] == "v2" for r in got)
    print(f"served by v1 {len(got) - v2}, by v2 {v2}")
