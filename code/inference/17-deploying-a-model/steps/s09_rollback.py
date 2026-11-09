import random
import runpy
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
from lab.base_model import base_model
from lab.chat import load_tokenizer
from lab.engine_ctl import ENGINE, Engine, ask
from lab.loadgen import replay
from lab.servesim import latency_report
from lab.trace import Request

PORTS = (30170, 30172)  # two engines, each a worker on its port and a router on the next
V1, V2 = base_model("small")[0], base_model("base")[0]  # SMALL serves; BASE replaces it
SECONDS, RATE = 24.0, 20.0
LOAD = 2.0  # seconds to load a model before it answers: a stand-in for a large one's minutes
release = runpy.run_path("steps/s01_artefact.py")  # the manifests and the probe
MANIFEST = {"v1": release["release"]("small", "v1"), "v2": release["release"]("base", "v2")}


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

    def begin(self, k, model, version, source=ENGINE):
        time.sleep(LOAD)
        self.engines[k] = Engine(model=model, port=PORTS[k], source=source).__enter__()
        self.versions[k] = version
        self.note(f"engine {k} serves {version}")

    def port(self, i):  # one request in ten to the canary, engine 1, once it serves v2
        k = 1 if 1 in self.active and self.versions[1] != "v1" and i % 10 == 0 else 0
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


def probed(fleet, k):  # the fixed prompts through engine k: as its release wrote them?
    tok, out = load_tokenizer(), []
    for text in release["PROBE"]:
        ids = tok.encode(text)[-40:]
        words = ask(PORTS[k] + 1, f"0 16 {' '.join(map(str, ids))}\n").split()
        out += [int(w) for w in words[:-1]]
    got = release["digest"](" ".join(map(str, out)).encode())
    ok = got == MANIFEST[fleet.versions[k]]["probe"]
    verdict = "as released" if ok else "NOT as released"
    fleet.note(f"probe of engine {k}, {fleet.versions[k]}: {verdict}")
    return ok


def canary(fleet, version="v2", model=V2, source=ENGINE):  # engine 1: new version, a tenth
    time.sleep(2.0)
    drained(fleet, 1)
    fleet.stop(1)
    fleet.begin(1, model, version, source)
    fleet.active, began = [0, 1], time.perf_counter()
    while time.perf_counter() - fleet.start < SECONDS - 2.0:  # the probe every 2 s
        if not probed(fleet, 1):  # roll back: no new requests, then the old version on it
            drained(fleet, 1)
            fleet.stop(1)
            fleet.begin(1, V1, "v1")
            fleet.note(f"rolled back {time.perf_counter() - began:.1f} s after the canary "
                       "began")
            return
        time.sleep(2.0)


def by_version(got, fleet):  # a dashboard: each version's traffic, errors and latency
    for v in sorted({v for _, v in fleet.went.values()}):
        mine = [r for r in got if fleet.went[r.index][1] == v]
        served = [r for r in mine if not r.refused]
        r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
        whole = np.median([q.done - q.arrival for q in served])
        print(f"{v:3}: {len(mine):3} requests, {len(mine) - len(served)} errors, "
              f"TTFT p50/p99 {1000 * r['ttft'][50]:4.1f}/{1000 * r['ttft'][99]:5.1f} ms, "
              f"whole answer p50 {1000 * whole:4.1f} ms")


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


def broken(where):  # chapter 16's first mutant: position embeddings read one place early
    for name in ("worker.cpp", "router.rs"):
        text = (ENGINE / name).read_text(encoding="utf8")
        text = text.replace("m.position[rows[r].position * d",
                            "m.position[std::max(rows[r].position - 1, 0) * d")
        (where / name).write_text(text, encoding="utf8")
    return where


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:  # the canary: v2's weights, a broken worker
        by_version(*run(partial(canary, source=broken(Path(tmp)))))
