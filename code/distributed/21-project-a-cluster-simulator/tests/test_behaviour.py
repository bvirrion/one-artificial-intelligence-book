"""Chapter 21: the acceptance conditions of the cluster simulator; the order of events; every hour accounted for;
common random numbers; and three mutants that must fail: progress kept through a failure, the cluster's rate taken
as a machine's, a cordon that is always on, and rack failures that leave their machines' old failures behind."""
import inspect
import math
import statistics
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import clustersim  # noqa: E402
from lab.clustersim import Clock, Job, Machines, exact_overhead, fixed, simulate, two_level  # noqa: E402
from s02_machines import failures as per_machine  # noqa: E402
from s03_rate_bug import failures as one_lifetime  # noqa: E402
from s04_job import run  # noqa: E402

MEAN, SAVE, RESTART = 1700.0, 1 / 6, 1 / 3


def mutant(old, new):
    """lab.clustersim with one line changed, as a module of its own."""
    source = inspect.getsource(clustersim)
    assert source.count(old) == 1, f"the mutation no longer applies: {old}"
    module = types.ModuleType("clustersim_mutant")
    sys.modules[module.__name__] = module
    try:
        exec(compile(source.replace(old, new), "clustersim_mutant", "exec"), module.__dict__)
    finally:
        del sys.modules[module.__name__]
    return module


def z_score(runs, exact):
    return (statistics.mean(runs) - exact) / (statistics.stdev(runs) / math.sqrt(len(runs)))


def test_failures_go_first_and_ties_keep_their_order():
    clock = Clock()
    clock.at(2.0, "segment")
    clock.at(2.0, "b", order=1)
    clock.at(2.0, "fail", order=0)
    clock.at(1.0, "early")
    assert [clock.next()[0] for _ in range(4)] == ["early", "fail", "segment", "b"]


def test_a_clock_that_does_not_move_is_an_error():
    clock = Clock(limit=1000)
    clock.at(5.0, "a")
    with pytest.raises(RuntimeError, match="stuck at 5"):
        while True:
            clock.next()
            clock.at(clock.now, "a")


def test_an_event_in_the_past_is_refused():
    clock = Clock()
    clock.at(3.0, "x")
    clock.next()
    with pytest.raises(AssertionError):
        clock.at(2.0, "y")


def test_no_failures_and_free_saves_cost_nothing():
    quiet = simulate(Machines(124, 1e18), Job(400.0, 0.0, RESTART), fixed(2.0))
    assert quiet.overhead == 0 and quiet.redone == 0 and quiet.stops == 0
    saving = simulate(Machines(124, 1e18), Job(400.0, SAVE, RESTART), fixed(2.0))
    assert math.isclose(saving.overhead, SAVE / 2.0)


def test_the_simulator_meets_the_exact_formula():
    runs = [simulate(Machines(124, MEAN), Job(400.0, SAVE, RESTART), fixed(2.0), seed=s).overhead for s in range(200)]
    assert abs(z_score(runs, exact_overhead(2.0, SAVE, MEAN / 124, RESTART))) < 3


def test_the_mutant_that_keeps_its_progress_fails_the_formula():
    exact = exact_overhead(1.0, SAVE, MEAN / 1000, RESTART)
    good = [run(1000, MEAN, 200.0, 1.0, SAVE, RESTART, seed=s) for s in range(20)]
    bad = [run(1000, MEAN, 200.0, 1.0, SAVE, RESTART, seed=s, rollback=False) for s in range(20)]
    assert abs(z_score(good, exact)) < 3 and z_score(bad, exact) < -10


def test_the_rate_bug_does_not_scale_with_the_cluster():
    year = 365 * 24.0
    assert 1.9 < per_machine(400, MEAN, year) / per_machine(200, MEAN, year) < 2.1
    assert one_lifetime(400, MEAN, year) == one_lifetime(200, MEAN, year)


def test_twice_the_machines_half_the_time_between_stops():
    between = {}
    for n in (250, 500):
        rs = [simulate(Machines(n, MEAN), Job(200.0, SAVE, RESTART), fixed(0.5), seed=s) for s in range(40)]
        between[n] = sum(r.wall - r.restarting for r in rs) / sum(r.stops for r in rs)
    assert abs(between[250] / between[500] - 2) < 0.1


@pytest.mark.parametrize("mech,cordon,policy", [
    ({}, None, fixed(0.646)),
    ({"rack": 16, "correlated": 0.5, "hard": 0.2}, None, two_level(0.25, 6)),
    ({"shape": 0.7, "bad": 2, "bad_factor": 30.0}, 2, fixed(0.5)),
    ({"spares": 8, "repair": 24.0, "hard": 0.2}, 3, two_level(0.25, 4)),
])
def test_every_hour_is_accounted_for(mech, cordon, policy):
    for seed in range(3):
        r = simulate(Machines(500, MEAN, **mech), Job(100.0, SAVE, RESTART, local=1 / 60), policy, seed=seed, cordon=cordon)
        parts = r.work + r.saving + r.redone + r.restarting + r.waiting
        assert math.isclose(r.wall, parts, rel_tol=1e-9), (r.wall, parts)
        assert min(r.saving, r.redone, r.restarting, r.waiting) >= 0


def test_two_policies_with_one_seed_meet_the_same_first_failures():
    a = simulate(Machines(500, MEAN), Job(50.0, SAVE, RESTART), fixed(0.5), seed=7, log=True)
    b = simulate(Machines(500, MEAN), Job(50.0, SAVE, RESTART), fixed(0.9), seed=7, log=True)
    assert [t for t, _ in a.log[:5]] == [t for t, _ in b.log[:5]]


def test_spares_remove_the_wait_and_none_free_means_waiting():
    job = Job(100.0, SAVE, RESTART)
    plenty = simulate(Machines(1000, MEAN, spares=200, repair=24.0), job, fixed(0.646), seed=1)
    assert plenty.waiting == 0
    none = simulate(Machines(1000, MEAN, spares=0, repair=24.0), job, fixed(0.646), seed=1)
    assert none.waiting > 0 and none.waiting <= 24.0 * none.stops + 1e-9


def cordons_by_default(module):
    r = module.simulate(module.Machines(500, MEAN), module.Job(100.0, SAVE, RESTART), module.fixed(0.5), seed=2)
    return r.cordoned


def test_no_cordon_retires_nothing_and_the_always_on_mutant_fails():
    assert cordons_by_default(clustersim) == 0
    always = mutant("if cordon and count[i] >= cordon:", "if True:")
    assert cordons_by_default(always) > 0


def machine_failure_rate(module, n=992):
    machines = module.Machines(n, MEAN, rack=16, correlated=0.5)
    # a long job: a stale failure is due a machine's lifetime after its rack's failure, thousands of hours later
    rs = [module.simulate(machines, module.Job(3000.0, SAVE, RESTART), module.fixed(1.0), seed=s) for s in range(4)]
    return sum(r.failures for r in rs) / sum(r.wall for r in rs) / (n / MEAN)


def test_racks_keep_the_machine_failure_rate_and_the_stale_event_mutant_fails():
    assert abs(machine_failure_rate(clustersim) - 1) < 0.05
    stale = mutant("if kind == FAIL and data[1] != version[data[0]]:", "if False:")
    assert machine_failure_rate(stale) > 1.2
