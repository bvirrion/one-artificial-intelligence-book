"""lab.servesim: the service-time model, its fit, and the scheduling loop on a virtual clock."""
import numpy as np
import pytest
from lab.servesim import Continuous, Cost, StaticBatch, fit_cost, fleet, latency_report, simulate
from lab.trace import Request, poisson_trace

COST = Cost(t_a=1.0, t_b=0.1, per_ctx=0.0, prefill_per_token=0.01)


def test_cost_and_fit():
    assert COST.step(4) == pytest.approx(1.4) and COST.prefill(10) == pytest.approx(1.1)
    points = [(b, 1e-3 + 2e-4 * b) for b in (1, 2, 4, 8, 16)]
    prefill = [(n, 1e-3 + 5e-5 * n) for n in (8, 32, 64)]
    cost = fit_cost(points, prefill)
    assert cost.t_a == pytest.approx(1e-3) and cost.t_b == pytest.approx(2e-4)
    assert cost.prefill_per_token == pytest.approx(5e-5)
    triples = [(b, c, 1e-3 + 2e-4 * b + 1e-6 * c) for b, c in ((1, 10), (2, 400), (4, 50), (8, 900), (16, 300))]
    assert fit_cost(triples).per_ctx == pytest.approx(1e-6)


def test_one_request_by_hand():
    rec = simulate([Request(0.5, 10, 4)], Continuous(), COST, slots=2)[0]
    assert rec.start == 0.5 and rec.first == pytest.approx(1.6)
    assert rec.times == pytest.approx([1.6, 2.7, 3.8, 4.9]) and rec.done == rec.times[-1]


def test_static_holds_the_batch_and_continuous_does_not():
    trace = [Request(0.0, 10, 2), Request(0.0, 10, 10), Request(0.0, 10, 2)]
    static = simulate(trace, StaticBatch(), COST, slots=2)
    cont = simulate(trace, Continuous(), COST, slots=2)
    assert static[2].start == pytest.approx(static[1].done)  # the third waits for the whole batch
    assert cont[2].start == pytest.approx(cont[0].done) and cont[2].start < static[2].start
    assert [len(r.times) for r in static] == [len(r.times) for r in cont] == [2, 10, 2]


def test_mean_in_system_is_rate_times_latency():
    records = simulate(poisson_trace(5, 200, (8, 24), (16, 96)), Continuous(), Cost(1e-3, 1e-4, 0, 1e-5), slots=8)
    grid = np.arange(0, max(r.done for r in records), 0.01)
    inside = np.array([sum(r.arrival <= t < r.done for r in records) for t in grid[::10]])
    span = grid[-1]
    rate, latency = len(records) / span, np.mean([r.done - r.arrival for r in records])
    assert inside.mean() == pytest.approx(rate * latency, rel=0.05)


def test_kv_limit():
    trace = [Request(0.0, 10, 10), Request(0.0, 10, 10)]
    held = simulate(trace, Continuous(), COST, slots=2, kv_limit=30)
    assert held[1].start == pytest.approx(held[0].done)
    with pytest.raises(RuntimeError, match="never admitted"):
        simulate([Request(0.0, 50, 10)], Continuous(), COST, slots=2, kv_limit=30)


def test_report_and_goodput():
    trace = [Request(0.0, 10, 2), Request(0.0, 10, 10), Request(0.0, 10, 2)]
    records = simulate(trace, StaticBatch(), COST, slots=2)
    report = latency_report(records, ttft_slo=3.0)
    ttft = sorted(r.first - r.arrival for r in records)
    assert report["requests"] == 3 and report["met"] == pytest.approx(2 / 3)
    assert report["goodput"] == pytest.approx(2 / max(r.done for r in records))
    assert report["ttft"][50] == pytest.approx(ttft[1])
    assert report["tokens_per_s"] == pytest.approx(14 / max(r.done for r in records))


class LastFirst(Continuous):
    """Admits the newest waiting request first, and counts what each tenant is charged."""

    def __init__(self):
        self.arrived, self.charged = [], {}

    def arrive(self, waiting, trace, i):
        self.arrived.append(i)

    def choose(self, waiting, trace, now):
        return len(waiting) - 1

    def charge(self, tenant, prompt, output):
        p, o = self.charged.get(tenant, (0, 0))
        self.charged[tenant] = (p + prompt, o + output)


def test_hooks_choose_charge_arrive():
    trace = [Request(0.0, 10, 3, tenant=0), Request(0.0, 10, 3, tenant=1), Request(0.0, 5, 2, tenant=1)]
    policy = LastFirst()
    recs = simulate(trace, policy, COST, slots=1)
    assert recs[2].start < recs[1].start < recs[0].start  # newest first, one slot
    assert policy.arrived == [0, 1, 2] and policy.charged == {0: (10, 3), 1: (15, 5)}


@pytest.mark.parametrize("chunk", [4, 16, 1000])
def test_chunked_prefill(chunk):
    trace = poisson_trace(2.0, 20.0, prompt=(40, 60), output=(4, 12), block=128)
    plain = simulate(trace, Continuous(), COST, slots=4)
    chunked = simulate(trace, Continuous(), COST, slots=4, chunk=chunk)
    for a, b in zip(plain, chunked, strict=True):
        assert len(a.times) == len(b.times) == a.output and b.first > b.start
    alone = simulate([Request(0.0, 10, 2)], Continuous(), COST, slots=1, chunk=4)[0]
    # three steps of prefill: 4, 4 and 2 tokens, each t_a plus its tokens; the last writes the first token
    assert alone.first == pytest.approx(3 * 1.0 + 0.01 * 10) and alone.done == pytest.approx(alone.first + 1.1)


def test_until_raises_while_requests_wait():
    trace = [Request(0.0, 10, 50), Request(0.1, 10, 2)]
    with pytest.raises(TimeoutError, match="1 requests still waiting at 5 s, the oldest since 0.1 s"):
        simulate(trace, Continuous(), COST, slots=1, until=5.0)
    assert len(simulate(trace, Continuous(), COST, slots=1, until=500.0)) == 2


class _First:
    def route(self, req, workers, now):
        return 0


class _RoundRobin:
    def __init__(self):
        self.n = -1

    def route(self, req, workers, now):
        self.n += 1
        return self.n % len(workers)


def test_a_fleet_of_one_is_simulate():
    trace = poisson_trace(8, 60, (8, 64), (4, 64), seed=3)
    cost = Cost(1e-3, 2e-4, 1e-6, 3e-5)
    one = simulate(trace, Continuous(), cost, 8, kv_limit=900)
    many = fleet(trace, _First(), cost, 3, 8, kv_limit=900)
    assert [r.times for r in one] == [r.times for r in many] and {r.worker for r in many} == {0}


def test_round_robin_over_a_fleet_is_simulate_per_worker():
    trace = poisson_trace(20, 30, (8, 64), (4, 64), seed=4)
    cost = Cost(1e-3, 2e-4, 0, 3e-5)
    records = fleet(trace, _RoundRobin(), cost, 3, 4)
    for k in range(3):
        alone = simulate(trace[k::3], Continuous(), cost, 4)
        assert [r.times for r in alone] == [r.times for r in records[k::3]]


def test_fleet_cache_and_models():
    a = Request(0.0, 40, 3, prefix=(1, 2))
    b = Request(10.0, 40, 3, prefix=(1, 2, 9))
    recs = fleet([a, b], _First(), COST, 1, 2, cache_blocks=8)
    assert recs[0].cached == 0 and recs[1].cached == 32
    assert recs[1].first - recs[1].start == pytest.approx(COST.prefill(8))
    small = fleet([a, b], _First(), COST, 1, 2, cache_blocks=1)  # block 2 evicts block 1: no leading run
    assert small[1].cached == 0
    other = Request(20.0, 10, 2, tenant=1)
    recs = fleet([a, other], _First(), COST, 1, 2, models=[0], swap=5.0)
    assert recs[1].start == pytest.approx(25.0)
    with pytest.raises(RuntimeError, match="holds model 0 and is busy"):
        fleet([a, Request(0.0, 10, 2, tenant=1)], _First(), COST, 1, 2, models=[0])
