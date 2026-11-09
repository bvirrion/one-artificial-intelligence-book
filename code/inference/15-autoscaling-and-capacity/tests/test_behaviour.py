"""What chapter 15's steps claim, on small cases: the busy meter grows the fleet where the queue does not; a new worker
serves only after its lag, a scale-down cancels launches first, the patient scaler keeps its workers through a dip,
and a warm worker serves at once; the minute model's lag and pool, and a forecast that uses no future minute; the
M/M/1 formula against the simulator; and a real worker that refuses traffic before it loads and answers after."""
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.export import latency_model
from lab.servesim import Continuous, Cost, fleet, simulate
from lab.trace import poisson_trace, varying_trace

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(name, end, replace=()) -> dict:
    src = (STEPS / name).read_text(encoding="utf8")
    for old, new in replace:
        assert old in src
        src = src.replace(old, new)
    ns: dict = {"__name__": "test"}
    exec(src[:src.index(end)], ns)
    return ns


@pytest.fixture(scope="module")
def scalers():
    """s10's scalers on short traces: the 40 minutes become 4."""
    return load("s10_warm_pool.py", '\nprint("warm', replace=[("MINUTES = 40", "MINUTES = 4")])


def test_the_busy_meter_buys_workers_the_queue_does_not(scalers):
    trace = poisson_trace(4, 120, "chat", "chat", seed=1)
    busy, queue = scalers["Autoscaler"](), scalers["QueueScaler"]()
    fleet(trace, busy, scalers["GPU"], 16, 32)
    fleet(trace, queue, scalers["GPU"], 16, 32)
    assert max(n for _, n, _ in busy.log) >= 8 and max(n for _, n, _ in queue.log) <= 2


def test_a_new_worker_serves_only_after_its_lag(scalers):
    trace = poisson_trace(20, 120, "chat", "chat", seed=2)
    scaler = scalers["QueueScaler"](lag=30.0)
    asked = {}
    original = scaler.launch

    def launch(now):
        ready = original(now)
        asked.setdefault(now, []).append(ready)
        return ready

    scaler.launch = launch
    records = fleet(trace, scaler, scalers["GPU"], 16, 32)
    assert all(ready == now + 30.0 for now, readies in asked.items() for ready in readies)
    first_start = {}
    for r in records:
        first_start[r.worker] = min(first_start.get(r.worker, math.inf), r.start)
    assert min(t for k, t in first_start.items() if k != 0) >= 30.0  # only worker 0 serves before


def test_a_scale_down_cancels_launches_first(scalers):
    s = scalers["QueueScaler"](lag=100.0)

    class Pool:
        load = 0

    pool = [Pool() for _ in range(16)]
    s.target = lambda pool, serving: 3
    s.route(None, pool, 10.0)
    assert sorted(s.ready.values()) == [0.0, 110.0, 110.0]
    s.target = lambda pool, serving: 1
    s.route(None, pool, 20.0)
    assert list(s.ready.values()) == [0.0]  # the two launches went, the serving worker stayed


def test_the_patient_scaler_keeps_its_workers_through_a_dip():
    ns = load("s09_flap.py", "\n\ndef waves", replace=[("MINUTES = 40", "MINUTES = 4")])
    s = ns["Patient"](hold=300.0)
    targets = iter([4, 1, 1, 1])
    ns["QueueScaler"].target = lambda self, pool, serving: next(targets)
    got = []
    for now in (10.0, 20.0, 200.0, 400.0):
        s.checked = now
        got.append(s.target(None, None))
    assert got == [4, 4, 4, 1]


def test_a_warm_worker_serves_at_once_and_is_paid(scalers):
    s = scalers["WarmScaler"](2, lag=300.0)
    assert s.launch(10.0) == 10.0 and s.launch(10.0) == 10.0 and s.launch(10.0) == 310.0
    assert s.warm == 0 and s.refills == [310.0, 310.0]
    s.ready = {0: 0.0}
    assert s.paid() == 3
    s.release(True)  # a loaded worker back to the pool instead of one replacement
    assert s.warm == 1 and s.refills == [310.0]


@pytest.fixture(scope="module")
def minute():
    return load("s13_plan.py", "\n\noptions = ")


def test_serving_takes_the_lag_to_scale_up_and_none_to_scale_down(minute):
    wanted = np.array([1, 1, 5, 5, 5, 5, 2, 2, 6, 6], dtype=float)
    assert minute["serving"](wanted, 2).tolist() == [1, 1, 1, 1, 5, 5, 2, 2, 2, 2]
    assert minute["serving"](wanted, 2, warm=2).tolist() == [1, 1, 3, 3, 5, 5, 2, 2, 4, 4]


def test_the_seasonal_forecast_uses_no_future_minute(minute):
    rate = minute["demand"](seed=3)
    changed = rate.copy()
    cut = 9 * minute["DAY"] + 333
    changed[cut:] *= 1.7
    a, b = minute["seasonal"](rate, 0.1, 30), minute["seasonal"](changed, 0.1, 30)
    assert np.array_equal(a[:cut], b[:cut]) and not np.array_equal(a, b)


def test_mm1_formula_against_the_simulator():
    ns = load("s02_knee.py", "\n\n# Calibration", replace=[("model, _ = base_model()", "model = None")])
    cost = Cost(1.391e-3, 0.2018e-3, 0.0, 0.0743e-3)
    outputs = [r.output for r in ns["trace"](10, 5000)]
    mu = 1 / (cost.prefill(8) + cost.step(1) * (sum(outputs) / len(outputs) - 1))
    sim = ns["mean_wait"](simulate(ns["trace"](0.5 * mu, 3000, seed=4), Continuous(), cost, 1))
    assert 0.75 < sim / (0.5 / (mu - 0.5 * mu)) < 1.05  # near the formula, a little below: CV under 1


def test_a_worker_refuses_traffic_before_it_loads_and_answers_after():
    ns = load("s07_ready.py", "\n\nWIDE = ", replace=[("PORT = 30150", "PORT = 30650")])
    model = latency_model()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.pt"
        torch.save(model.state_dict(), path)
        worker = ns["launch"](path, 30650)
        try:
            with pytest.raises(ConnectionRefusedError):
                ns["ask"](30650, [1, 2, 3])
            ns["wait_ready"](30650)
            ids = [330, 428, 291, 259]
            with torch.no_grad():
                logits = model(torch.tensor([ids]))[0, -1]
            logits[512:] = float("-inf")
            assert ns["ask"](30650, ids) == int(logits.argmax())
        finally:
            worker.kill()
            worker.wait()


def test_the_spike_trace_is_what_the_prose_says(scalers):
    spike = varying_trace(scalers["spike"], 1800, "chat", "chat", seed=2)
    during = sum(1 for r in spike if 600 <= r.t < 1200) / 600
    outside = sum(1 for r in spike if r.t < 600 or r.t >= 1200) / 1200
    assert 18 < during < 22 and 4 < outside < 6
