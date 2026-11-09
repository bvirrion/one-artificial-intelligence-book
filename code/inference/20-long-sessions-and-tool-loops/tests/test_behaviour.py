"""What chapter 20's steps claim, on small cases: a session resends its context, so each prompt starts with the
last prompt and answer; the bill of a turn is a read of the cached part and a write of the rest; keeping warm never
costs more than a miss within the refresh rule; compaction shrinks later prompts; a value at the head makes every
turn miss; chunked prefill bounds the gaps; and the engine refuses a prompt past its block (ports 30700-30701)."""
import io
import math
import runpy
import shutil
import socket
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from lab.engine_ctl import Engine

STEPS = Path(__file__).resolve().parents[1] / "steps"
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_sessions_resend_their_context():
    st = step("s01_traffic.py")
    for kind in st["KINDS"]:
        for s in step("s03_quadratic.py")["by_session"](st["sessions"](kind, 50)):
            assert s[0].prompt == s[0].new and [r.k for r in s] == list(range(len(s)))
            for prev, r in zip(s[:-1], s[1:], strict=True):
                assert r.prompt == prev.prompt + prev.output + r.new and r.t > prev.t
                assert r.prompt + r.output <= st["WINDOW"]


def test_bill_hits_and_misses():
    st = step("s04_turn_gap.py")
    Turn, S = st["Turn"], st["KINDS"]["agent"]["system"]
    s = [Turn(0, 0, 0.0, S + 100, S + 100, 10, 0.0), Turn(0, 1, 10.0, S + 300, 190, 10, 9.0),
         Turn(0, 2, 400.0, S + 500, 190, 10, 389.0, 1)]
    (c0, h0), (c1, h1), (c2, h2) = st["bill"](s)
    assert not h0 and h1 and not h2
    assert c1 == pytest.approx(0.1 * (S + 100) + 1.25 * 200)
    assert c2 == pytest.approx(0.1 * S + 1.25 * 500)
    assert [h for _, h in st["bill"](s, ttl=math.inf)] == [False, True, True]


def test_keep_warm_compaction_and_head():
    st = step("s08_head_insert.py")
    groups = st["by_session"](st["sessions"]("agent", 200))
    for s in groups:
        warm, paid = st["keep_warm"](s, limit=11), st["bill"](s)
        for (w, _), (p, _), prev, r in zip(warm, paid, [None, *s[:-1]], s, strict=True):
            n = (r.t - prev.t) // 270 if prev is not None else 0  # the refreshes the pause needs
            if prev is not None and n <= 11 and n * 0.1 * prev.prompt <= 1.15 * (prev.prompt - 3000):
                assert w <= p + 1e-9  # the rule: refreshes cheaper than the write they avoid
        assert not any(h for (_, h), r in zip(st["at_head"](s), s, strict=True))
        assert len(st["compact"](s, math.inf)) == len(s)
    long = max(groups, key=len)
    assert len(st["compact"](long, 16_000)) > len(long)  # the summarising calls


def test_chunked_prefill_bounds_the_gaps():
    st = step("s09_scheduling.py")
    trace = st["mixed"](seconds=120)
    gaps = {}
    for chunk in (None, 512):
        records = st["simulate"](trace, st["Continuous"](), st["COST"], slots=32, chunk=chunk)
        gaps[chunk] = max(np.diff(r.times).max() for r in records if r.tenant == 0 and len(r.times) > 1)
    assert gaps[512] < 0.1 < gaps[None]


@needs_both
def test_engine_refuses_past_the_block():
    with Engine(tier="latency", block_size=2048, port=30700):
        for n, word in ((2000, "end"), (2040, "error")):
            with socket.create_connection(("127.0.0.1", 30701), timeout=30) as conn:
                conn.sendall(f"0 16 {' '.join(['7'] * n)}\n".encode())
                lines = conn.makefile().read().split()
            assert word in lines
