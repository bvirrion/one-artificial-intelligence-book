"""What chapter 18's steps claim, on small cases: the load generator retries and gives up as its clients would, a
storm of retries outlives its cause in the simulator while a retry budget or deadlines end it, jitter spreads
retries, ejection finds the slow worker, a flipped bit moves the digest, and the fast page sees the fast fault."""
import io
import os
import runpy
import shutil
import signal
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from lab.engine_ctl import Engine
from lab.trace import Request

HERE = Path(__file__).resolve().parents[1]
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


def recovered(good, rate, after):
    return any(good[s:s + 10].mean() >= 0.9 * rate for s in range(after, len(good) - 10))


def stall(pid):  # the worker stops for 1.5 s, 0.4 s into the run
    time.sleep(0.4)
    os.kill(pid, signal.SIGSTOP)
    time.sleep(1.5)
    os.kill(pid, signal.SIGCONT)


@needs_both
def test_clients_give_up_and_retry_on_a_stalled_engine():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    trace = [Request(0.05 * i, 16, 40, prefix=(i,)) for i in range(30)]
    for retries in (0, 2):
        with Engine(port=30680, limit=100_000) as engine:
            stopper = threading.Thread(target=stall, args=(engine.procs[0].pid,))
            stopper.start()
            got = engine.replay(trace, timeout=60, give_up=0.5, retries=retries)
            stopper.join()
        if retries == 0:
            assert all(r.attempts == 1 for r in got)
            assert any(r.refused == "gave up" for r in got)
        else:
            assert max(r.attempts for r in got) > 1 and all(r.attempts <= 3 for r in got)
            assert sum(r.attempts for r in got) > len(got)


def test_retries_keep_the_simulated_engine_down_and_a_budget_or_deadlines_do_not():
    s05, s07, s08 = step("s05_metastable.py"), step("s07_budget.py"), step("s08_deadline.py")
    rate = s05["RATE"]
    assert recovered(s05["simulate"](retries=0)[1], rate, 61)
    assert not recovered(s05["simulate"]()[1], rate, 61)
    assert recovered(s05["simulate"](cut=(300.0, 320.0))[1], rate, 320)
    assert recovered(s07["simulate"](budget=0.1)[1], rate, 61)
    plain, cut = s08["simulate"](), s08["simulate"](deadline=True)
    assert recovered(cut[1], rate, 61) and cut[2].sum() < plain[2].sum() / 100


def test_jitter_spreads_retries():
    s06 = step("s06_backoff.py")
    flat, spread = (np.histogram(s06["retries"](j), bins=16, range=(0.0, 8.0))[0] for j in (False, True))
    assert flat.max() == s06["CLIENTS"] and spread.max() < 0.7 * s06["CLIENTS"]
    assert (flat > 0).sum() == 3 and (spread > 0).sum() > 8


def test_ejection_takes_out_the_slow_worker():
    s09 = step("s09_bad_machine.py")
    with redirect_stdout(io.StringIO()) as out:
        got = s09["simulate"](eject=True)
    assert "worker 3 out" in out.getvalue()
    late = [w for t, w in got.values()]
    assert late.count(3) < len(late) / 50


def test_every_flipped_bit_moves_the_digest():
    s10 = step("s10_silent.py")
    model, digest = s10["model"], s10["digest"]
    assert all(digest(s10["flipped"](model, bit)) != digest(model) for bit in range(0, 32, 3))


def test_the_fast_page_sees_the_fast_fault_only():
    s12 = step("s12_burn_alert.py")
    firing = s12["RULES"]["page: 1 h and 5 min over 14.4"]
    start, length, _ = s12["FAULTS"]["fast"]
    assert firing[start:start + length].any() and not firing[:start].any()
