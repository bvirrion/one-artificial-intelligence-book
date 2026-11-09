"""Measured data for chapter 9's charts: decode step time against the batch in PyTorch and in C++ (s01, s02); goodput
against load for static and continuous batching, run and simulated (s09, s11); and the 99th percentile latency an
open-loop and a closed-loop client report from the same stalled server (s05, s06). Not run by tools/figdata.sh: its
digits depend on the machine and on its load. About seven minutes."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.base_model import base_model
from lab.export import engine_dir
from lab.kv import generate_cached
from lab.pyengine import PyEngine
from lab.servesim import Continuous, StaticBatch, fit_cost, latency_report, simulate
from lab.trace import poisson_trace

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SIZES = (1, 2, 4, 8, 16, 32, 64)
LENGTHS = {"prompt": (8, 24), "output": (16, 96), "block": 128}


def torch_steps(model):
    engine, out = PyEngine(model, max(SIZES), Continuous()), []
    for batch in SIZES:
        slots = list(range(batch))
        for slot in slots:
            engine.prefill(slot, list(range(100, 116)))
        best = float("inf")
        for _ in range(20):
            engine.position[slots] = 16
            start = time.perf_counter()
            engine.decode(slots, [1] * batch)
            best = min(best, time.perf_counter() - start)
        out.append(best)
    return out


def cpp_steps():
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}  # python is the venv's
    subprocess.run(["bash", "steps/s02_batch_cost_cpp.sh"], cwd=HERE, check=True, capture_output=True, env=env)
    return [float(line.split()[1]) for line in (engine_dir() / "batch_cost.txt").read_text().splitlines()]


def goodput_rows(model):
    engine = PyEngine(model, 8, Continuous())
    engine.run(poisson_trace(30, 10.0, seed=9, **LENGTHS))
    cost = fit_cost(engine.log["decode"], engine.log["prefill"])
    rows = []
    for rate in (10, 20, 30, 40, 50, 60):
        trace = poisson_trace(rate, 15.0, **LENGTHS)
        row = [rate]
        for scheduler in (StaticBatch(), Continuous()):
            row.append(latency_report(PyEngine(model, 8, scheduler).run(trace), ttft_slo=0.25)["goodput"])
            row.append(latency_report(simulate(trace, scheduler, cost, 8), ttft_slo=0.25)["goodput"])
        rows.append(row)
    return rows


def loop_rows(model):
    """One sequence at a time, 32 tokens, a 2 s stall at 5 s of a 15 s run; p99 latency as each client sees it."""
    prompt = torch.tensor([list(range(100, 116))])

    def serve(start, stalled):
        if not stalled[0] and time.perf_counter() - start >= 5.0:
            stalled[0] = True
            time.sleep(2.0)
        generate_cached(model, prompt, 32, temperature=0)

    service = min(timed(serve, 0, [True]) for _ in range(5))
    rows = []
    for load in (0.2, 0.4, 0.6, 0.8):
        start, stalled, closed = time.perf_counter(), [False], []
        while time.perf_counter() - start < 15.0:  # one user who thinks service x (1/load - 1) between requests
            closed.append(timed(serve, start, stalled))
            time.sleep(service * (1 / load - 1))
        closed_rate = len(closed) / (time.perf_counter() - start)
        start, stalled, opened = time.perf_counter(), [False], []
        for req in poisson_trace(closed_rate, 15.0, 16, 32):
            time.sleep(max(0.0, req.t - (time.perf_counter() - start)))
            serve(start, stalled)
            opened.append(time.perf_counter() - start - req.t)
        rows.append((closed_rate, 1000 * np.percentile(closed, 99), 1000 * np.percentile(opened, 99)))
    return rows


def timed(f, *args):
    start = time.perf_counter()
    f(*args)
    return time.perf_counter() - start


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = base_model()
    steps = zip(SIZES, torch_steps(model), cpp_steps(), strict=True)
    (OUT / "measured_steps.csv").write_text("batch,torch_ms,cpp_ms\n" + "".join(
        f"{b},{1000 * t:.4f},{1000 * c:.4f}\n" for b, t, c in steps))
    (OUT / "measured_goodput.csv").write_text("rate,static_run,static_sim,continuous_run,continuous_sim\n" + "".join(
        ",".join(f"{x:.2f}" for x in row) + "\n" for row in goodput_rows(model)))
    (OUT / "measured_loops.csv").write_text("rate,closed_p99_ms,open_p99_ms\n" + "".join(
        f"{r:.2f},{c:.1f},{o:.1f}\n" for r, c, o in loop_rows(model)))
    meta = (f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
            f"torch {torch.__version__}\n")
    for name in ("measured_steps", "measured_goodput", "measured_loops"):
        (OUT / f"{name}.meta").write_text(meta)


if __name__ == "__main__":
    main()
