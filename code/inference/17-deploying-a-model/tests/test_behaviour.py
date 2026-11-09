"""What chapter 17's steps claim, on small cases: a manifest names its parts by digest, the check refuses a release
served with another tokeniser, the load generator counts requests lost to a stopped engine, and a rolling swap
loses none."""
import os
import runpy
import shutil
import threading
import time
from pathlib import Path

import pytest
from lab.base_model import base_model
from lab.chat import ChatTokenizer
from lab.engine_ctl import Engine
from lab.export import export_weights
from lab.loadgen import replay
from lab.trace import Request

HERE = Path(__file__).resolve().parents[1]
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


@pytest.fixture(autouse=True)
def in_chapter(monkeypatch):
    monkeypatch.chdir(HERE)  # the steps read each other by their path from the chapter


def step(name):
    return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def test_manifest_names_every_part():
    m = step("s01_artefact.py")["release"]("small", "v1")
    assert set(m) == {"version", "tier", "weights", "tokenizer", "config", "engine", "sampler", "probe"}
    assert all(len(m[k]) == 12 for k in ("weights", "tokenizer", "engine", "probe"))


def test_check_refuses_another_tokeniser():
    s01 = step("s01_artefact.py")
    model, tok = base_model("small")
    manifest = s01["release"]("small", "v1")
    pairs = list(tok.merges)
    other = ChatTokenizer([pairs[1], pairs[0], *pairs[2:]])  # two merges in each other's place
    digest = s01["digest"]
    assert digest(repr(sorted(tok.merges.items())).encode()) == manifest["tokenizer"]
    assert digest(repr(sorted(other.merges.items())).encode()) != manifest["tokenizer"]
    assert export_weights(model).exists()


@needs_both
def test_a_stopped_engine_loses_requests_and_a_drained_one_does_not(tmp_path):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    small = base_model("small")[0]
    trace = [Request(0.1 * i, 24, 16, prefix=(i,)) for i in range(40)]
    engine = Engine(model=small, port=30670).__enter__()

    def stop_at(t):
        time.sleep(t)
        engine.__exit__()

    killer = threading.Thread(target=stop_at, args=(2.0,))
    killer.start()
    got = replay(trace, "127.0.0.1", 30671, timeout=30)
    killer.join()
    lost = [r for r in got if r.refused in ("unreachable", "cut")]
    assert lost and all(r.arrival >= 1.5 for r in lost)  # nothing before the stop is lost
    with Engine(model=small, port=30672) as a, Engine(model=small, port=30674) as b:
        engines, active = {0: a, 1: b}, [0, 1]

        def drain_and_swap():
            time.sleep(1.0)
            active.remove(0)
            while (s := engines[0].stats())["running"] + s["waiting"] > 0:
                time.sleep(0.05)
            time.sleep(0.5)
            engines[0].__exit__()
            engines[0] = Engine(model=small, port=30672).__enter__()
            active.append(0)

        worker = threading.Thread(target=drain_and_swap)
        worker.start()
        got = replay(trace, "127.0.0.1", lambda i: (30672, 30674)[active[i % len(active)]] + 1, timeout=30)
        worker.join()
        engines[0].__exit__()
    assert all(not r.refused for r in got)
