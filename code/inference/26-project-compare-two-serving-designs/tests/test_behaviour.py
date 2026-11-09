"""What chapter 26's steps rely on, without a measured run: the trace and the two assignments, the rule that
says a request was good, the port check against a real engine, the planted slowdown, the paired order, the
verdict, and the routers and caches of the simulation. One engine starts, on port 30760."""
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from lab.engine_ctl import Engine
from lab.servesim import fleet

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def steps():
    os.chdir(HERE)
    return {s: runpy.run_path(f"steps/{s}.py") for s in ("s02_trace", "s08_paired", "s11_sim_scale",
                                                         "s13_mutant")}


def test_designs_split_one_trace(steps):
    T = steps["s02_trace"]
    trace, where = T["TRACE"], T["assign"](T["TRACE"])
    assert len(trace) == 134 and sum(r.session >= 1000 for r in trace) == 27
    assert where["A"][:4] == [0, 1, 0, 1]
    engines = {}
    for r, k in zip(trace, where["B"], strict=True):
        assert engines.setdefault(r.session, k) == k  # every turn of a session on one engine
    assert T["make"]() == trace  # fixed seeds: the same trace every time


def test_good_needs_both_targets_and_no_refusal(steps):
    Q = steps["s08_paired"]["Q"]
    rec = SimpleNamespace(arrival=0.0, first=0.4, done=0.4 + 0.019 * 9, times=[0.0] * 10, refused=None)
    assert Q["good"](rec)
    assert not Q["good"](SimpleNamespace(**{**vars(rec), "first": 0.6, "done": 0.6 + 0.019 * 9}))
    assert not Q["good"](SimpleNamespace(**{**vars(rec), "done": 0.4 + 0.021 * 9}))
    assert not Q["good"](SimpleNamespace(**{**vars(rec), "refused": "rejected"}))


def test_the_port_check_sees_a_running_engine(steps):
    free = steps["s08_paired"]["S"]["free"]
    with Engine(port=30760):
        assert not free(30760) and not free(30761)
    assert free(30760) and free(30761)


def test_the_planted_slowdown_is_one_busy_wait_after_each_step(steps, tmp_path):
    source = steps["s13_mutant"]["slower"](tmp_path / "slow", 1.15)
    text = (source / "worker.cpp").read_text(encoding="utf8")
    assert text.count("< spent * 1.15;) {}") == 1 and (source / "router.rs").exists()


def test_pairs_alternate_and_the_verdict_needs_interval_and_floor(steps):
    P = steps["s08_paired"]
    order = []
    pairs = P["paired"]({d: lambda d=d: order.append(d) or {"x": 1} for d in "AB"}, 4)
    assert "".join(order) == "ABBAABBA" and [list(p) for p in pairs][1] == ["B", "A"]
    assert P["verdict"]([0.10, 0.12, 0.08, 0.11, 0.09, 0.10], 0.05)[3] == "higher"
    assert P["verdict"]([0.03, 0.04, 0.02, 0.03, 0.04, 0.02], 0.05)[3] == "no difference shown"
    assert P["verdict"]([0.10, -0.10, 0.12, -0.08, 0.09, -0.11], 0.0)[3] == "no difference shown"


def test_bounded_routing_leaves_a_busy_session_worker(steps):
    route = steps["s11_sim_scale"]["Design"]("B, bounded").route
    workers = [SimpleNamespace(load=10), SimpleNamespace(load=0)]
    assert route(SimpleNamespace(session=0), workers, 0.0) == 1
    assert steps["s11_sim_scale"]["Design"]("B").route(SimpleNamespace(session=0), workers, 0.0) == 0


def test_session_routing_keeps_more_prefixes_cached_on_a_fleet(steps):
    F = steps["s11_sim_scale"]
    trace = F["D"]["T"]["make"](F["PER_WORKER"] * 16, 20.0)
    share = {k: (lambda rs: sum(r.cached for r in rs) / sum(r.prompt for r in rs))(
        fleet(trace, F["Design"](k), F["GPU"], 16, F["SLOTS"], cache_blocks=F["CACHE"])) for k in "AB"}
    assert share["B"] > share["A"] + 0.1
