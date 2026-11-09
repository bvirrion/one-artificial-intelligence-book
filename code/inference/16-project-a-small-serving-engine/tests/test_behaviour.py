"""What chapter 16's steps claim, on small cases: each worker step's self-test, the router's slow client, the lab
sources equal to s05 and s08, the engine's tokens equal to Python's under load with its blocks all given back, a
fully cached prompt served right, a refusal when the slots are full, an open-loop client against a closed one,
and the unchained-hash mutant caught by the planted pair."""
import shutil
import subprocess
from dataclasses import replace

import pytest
import torch
from lab.engine_ctl import ENGINE, Engine
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.loadgen import replay
from lab.trace import Request, chat_trace, prompt_tokens

STEPS = __import__("pathlib").Path(__file__).resolve().parents[1] / "steps"
needs_gcc = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
needs_rustc = pytest.mark.skipif(not shutil.which("rustc"), reason="no rustc")
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


def run_step(name, tmp_path):
    exe = tmp_path / name
    if name.endswith("rs"):
        cmd = ["rustc", "--edition", "2021", "-O", "-o", str(exe), str(STEPS / name)]
    else:
        cmd = ["g++", "-std=c++20", "-O2", "-o", str(exe), str(STEPS / name)]
    subprocess.run(cmd, check=True, capture_output=True)
    return subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout


@needs_gcc
def test_worker_self_tests(tmp_path):
    assert run_step("s02_worker.cpp", tmp_path).strip().endswith("equal to one at a time: yes")
    assert "tokens equal one at a time: yes; blocks free at the end: 12 of 12" in run_step("s03_worker.cpp", tmp_path)
    s04 = run_step("s04_worker.cpp", tmp_path).splitlines()
    assert s04[1].endswith("equal: yes") and s04[2].endswith("equal: no")  # the staged bug
    assert all(line.endswith("yes") or "yes;" in line for line in run_step("s05_serve.cpp", tmp_path).splitlines())


@needs_rustc
def test_router_slow_client(tmp_path):
    assert run_step("s07_router.rs", tmp_path).strip().endswith("tokens: no")  # the first router waits on it
    assert run_step("s08_router.rs", tmp_path).strip().endswith("tokens: yes")


def test_lab_engine_is_s05_and_s08():
    worker = (STEPS / "s05_serve.cpp").read_text().replace('"../../../lab/engine/forward.hpp"', '"forward.hpp"')
    assert (ENGINE / "worker.cpp").read_text() == worker
    assert (ENGINE / "router.rs").read_text() == (STEPS / "s08_router.rs").read_text()


@torch.no_grad()
def python(model, req):
    """Greedy tokens and the gap between the two best logits at each."""
    cache, out, gaps = KVCache(model.cfg), [], []
    logits = forward_cached(model, torch.tensor([prompt_tokens(req)]), cache)[0, -1]
    while len(out) < req.output:
        logits[list(SPECIALS)] = float("-inf")
        top = logits.topk(2)
        out.append(int(top.indices[0]))
        gaps.append(float(top.values[0] - top.values[1]))
        logits = forward_cached(model, torch.tensor([out[-1:]]), cache)[0, -1]
    return out, gaps


def agrees(tokens, ref):
    out, gaps = ref
    k = next((i for i, (a, b) in enumerate(zip(tokens, out, strict=True)) if a != b), None)
    return k is None or gaps[k] < 1e-3


PLANTED = [Request(0.0, 32, 20, prefix=(11, 12)), Request(0.3, 32, 20, prefix=(12, 13)),
           Request(0.6, 48, 20, prefix=(11, 12, 14)), Request(1.2, 48, 20, prefix=(11, 12, 14))]


@needs_both
def test_engine_under_load_and_its_blocks():
    trace = sorted(chat_trace(6.0, 3.0, seed=1, block=256) + PLANTED, key=lambda r: r.t)
    with Engine(block_size=256, port=30660) as engine:
        got = engine.replay(trace, timeout=60)
        stats = engine.stats()
    assert all(not r.refused and len(r.tokens) == r.output for r in got)
    assert all(agrees(r.tokens, python(engine.model, req)) for r, req in zip(got, trace, strict=True))
    assert stats["free"] + stats["cached"] == stats["total"] and stats["running"] == 0 and stats["hits"] > 0


@needs_both
def test_full_slots_refuse_at_once():
    long = Request(0.0, 16, 200, prefix=(21,))
    with Engine(block_size=256, port=30662, slots=1, limit=0) as engine:
        got = engine.replay([long, replace(long, t=0.008)], timeout=30)  # while the first runs
    assert got[0].refused is None and got[1].refused == "rejected" and got[1].done - got[1].start < 0.05


@needs_both
def test_open_loop_sends_on_time_and_closed_does_not():
    trace = [Request(0.01 * k, 16, 230, prefix=(30 + k,)) for k in range(10)]  # each runs ~40 ms
    with Engine(block_size=256, port=30664) as engine:
        open_ = replay(trace, "127.0.0.1", engine.router_port, timeout=30)
        closed = replay(trace, "127.0.0.1", engine.router_port, closed=True, timeout=30)
    assert max(r.start - r.arrival for r in open_) < 0.05
    assert max(r.start - r.arrival for r in closed) > 0.1


@needs_both
def test_the_planted_pair_catches_an_unchained_hash(tmp_path):
    for name in ("worker.cpp", "router.rs"):
        text = (ENGINE / name).read_text()
        (tmp_path / name).write_text(text.replace("s->hashes.push_back(h = chain(h,", "s->hashes.push_back(chain(h,"))
    with Engine(block_size=256, port=30666, source=tmp_path) as engine:
        got = engine.replay(PLANTED[:2], timeout=30)
    assert agrees(got[0].tokens, python(engine.model, PLANTED[0]))
    assert not agrees(got[1].tokens, python(engine.model, PLANTED[1]))  # it took the first one's block 1
