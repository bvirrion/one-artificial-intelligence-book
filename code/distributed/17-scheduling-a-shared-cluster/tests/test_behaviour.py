"""lab.schedsim as the chapter teaches it: event order, conservation, the policies' rules, preemption's accounting,
fair share and DRF; and mutants that the tests must catch."""
import math
import random
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from lab import schedsim
from lab.schedsim import (
    DAY,
    Free,
    Job,
    Run,
    backfill,
    drf,
    drf_divisible,
    fair_share,
    fifo,
    greedy,
    offered,
    priority,
    shadow,
    simulate,
    workload,
)

HERE = Path(__file__).resolve().parents[1]


def small(seed, n=40, slots=8):
    rng = random.Random(seed)
    jobs, t = [], 0.0
    for i in range(n):
        t += rng.expovariate(1.0)
        runtime = round(rng.uniform(0.5, 6.0), 2)
        jobs.append(Job(f"j{i}", rng.choice([1, 1, 2, 4, 8]), runtime, team=rng.choice("abc"), arrival=round(t, 2)))
    return jobs


def concurrent(jobs, result):
    """The largest number of slots held at once, from the start and end times."""
    edges = sorted([(result.end[j.id], -j.size) for j in jobs] + [(result.start[j.id], j.size) for j in jobs])
    held = peak = 0
    for _, d in edges:  # ends sort before starts at equal times
        held += d
        peak = max(peak, held)
    return peak


def test_the_hand_loop_and_the_lab_agree():
    """s01's loop and lab.schedsim give the same starts and ends for the same three jobs."""
    out = subprocess.run([sys.executable, "steps/s01_events.py"], cwd=HERE, capture_output=True, text=True,
                         check=True).stdout
    jobs = [Job("a", 3, 60, arrival=0), Job("b", 4, 30, arrival=1), Job("c", 1, 10, arrival=2)]
    r = simulate(jobs, 4)
    for j in jobs:
        assert f"{r.start[j.id]:>4}  {j.id} starts" in out
        assert f"{r.end[j.id]:>4}  {j.id} ends" in out
    assert (r.start, r.end) == ({"a": 0, "b": 60, "c": 90}, {"a": 60, "b": 90, "c": 100})


def test_an_end_frees_its_slots_for_an_arrival_at_the_same_time():
    r = simulate([Job("a", 4, 10, arrival=0), Job("b", 4, 5, arrival=10)], 4)
    assert r.start["b"] == 10


def test_fifo_keeps_its_old_interface():
    """Chapter 15 and lab.minislurm call fifo with a plain number of free slots."""
    jobs = [Job("a", 2, 1.0), Job("b", 3, 1.0), Job("c", 1, 1.0)]
    assert [j.id for j in fifo(jobs, 4)] == ["a"]
    assert [j.id for j in greedy(jobs, 4)] == ["a", "c"]


@pytest.mark.parametrize("policy", [fifo, greedy, backfill])
@pytest.mark.parametrize("seed", range(5))
def test_every_job_runs_once_for_its_runtime_and_the_machine_is_never_over_full(policy, seed):
    jobs = small(seed)
    r = simulate(jobs, 8, policy)
    assert set(r.start) == set(r.end) == {j.id for j in jobs}
    for j in jobs:
        assert r.start[j.id] >= j.arrival
        assert r.end[j.id] - r.start[j.id] == pytest.approx(j.runtime)
    assert concurrent(jobs, r) <= 8


@pytest.mark.parametrize("seed", range(5))
def test_fifo_starts_jobs_in_arrival_order(seed):
    jobs = small(seed)
    r = simulate(jobs, 8, fifo)
    starts = [r.start[j.id] for j in jobs]
    assert starts == sorted(starts)


def random_state(rng, node=None):
    """A machine with running jobs whose limits are known, and a queue whose head does not fit."""
    free = Free([node] * (16 // node), node) if node else Free(16)
    running = {}
    for i in range(rng.randint(2, 6)):
        job = Job(f"r{i}", rng.choice([1, 2, 4, 8]), 1.0, requested=round(rng.uniform(0.5, 10), 2))
        if free.fits(job):
            running[job.id] = Run(job, 0.0, free.take(job), 0, job.requested)
    queue = [Job(f"q{i}", rng.choice([1, 2, 4, 8, 16]), 1.0, requested=round(rng.uniform(0.5, 10), 2),
                 arrival=0.1 * i) for i in range(8)]
    return free, running, queue


def reservation_kept(policy, rng, node=None):
    """Whether the policy's starts leave the head of the queue (the first job fifo would not start) a reservation
    no later than the one it has when only fifo's starts are placed."""
    free, running, queue = random_state(rng, node)
    ends = [(r.ends_by, r.where) for r in running.values()]

    def reservation(started):
        after, placed = free.copy(), []
        for job in started:  # placed in order, as the engine places them
            placed.append((job.limit, after.take(job)))
        return shadow(head, after, ends + placed)

    first = fifo(queue, free.copy())
    if len(first) == len(queue):
        return True
    head = queue[len(first)]
    started = policy(queue, free.copy(), 0.0, running)
    return head in started or reservation(started) <= reservation(first) + 1e-9


@pytest.mark.parametrize("node", [None, 4])
def test_backfill_never_delays_the_head_past_its_reservation(node):
    rng = random.Random(0)
    for _ in range(400):
        assert reservation_kept(backfill, rng, node)


def test_mutant_greedy_ignores_the_reservation_and_is_caught():
    rng = random.Random(0)
    assert not all(reservation_kept(greedy, rng) for _ in range(400))


def test_free_places_large_jobs_on_whole_nodes_and_fits_differ():
    free = Free([5] * 8, node=8)
    assert free.total == 40 and not free.fits(Job("x", 32, 1.0)) and free.fits(Job("y", 5, 1.0))
    first, best, spread = (Free([8, 3, 6], node=8, fit=f) for f in ("first", "best", "spread"))
    small_job = Job("s", 2, 1.0)
    assert first.take(small_job) == ((0, 2),)
    assert best.take(small_job) == ((1, 2),)
    assert spread.take(small_job) == ((0, 2),)
    assert Free([8, 8, 2], node=8).take(Job("big", 16, 1.0)) == ((0, 8), (1, 8))


def test_a_stopped_job_keeps_its_last_save_and_the_books_balance():
    """A low job saving every 2 h is stopped at 5 h: it keeps 4 h, loses 1 h, and runs 6 h more."""
    low = Job("low", 4, 10.0, every=2.0)
    high = Job("high", 4, 1.0, arrival=5.0, priority=1)
    r = simulate([low, high], 4, priority, preempt=True, window=20.0)
    assert r.stops == 1 and r.start["high"] == 5.0
    assert r.start["low"] == 6.0 and r.end["low"] == 12.0
    assert r.lost == pytest.approx(4 * 1.0)
    assert r.allocated == pytest.approx(4 * (5 + 1 + 6))
    assert r.allocated == pytest.approx(r.useful + r.lost + sum(r.idle.values()))


def test_a_job_that_never_saves_starts_over_and_a_grace_period_saves_all():
    low = Job("low", 4, 10.0)
    high = Job("high", 4, 1.0, arrival=5.0, priority=1)
    r = simulate([low, high], 4, priority, preempt=True, window=30.0)
    assert r.end["low"] == 16.0 and r.lost == pytest.approx(20.0)
    saving = replace(low, every=100.0, save=0.5)
    r = simulate([saving, high], 4, priority, preempt=True, grace=1.0, window=30.0)
    assert r.start["high"] == 5.5  # the save holds the slots for half an hour
    assert r.end["low"] == pytest.approx(6.5 + 5.0)
    assert r.lost == pytest.approx(4 * 0.5)


def test_preemption_stops_only_lower_priorities_and_only_when_it_helps():
    a = Job("a", 4, 10.0, priority=1)
    b = Job("b", 4, 1.0, arrival=1.0, priority=1)
    r = simulate([a, b], 4, priority, preempt=True)
    assert r.stops == 0 and r.start["b"] == 10.0
    c = Job("c", 2, 10.0)
    e = Job("e", 2, 10.0, priority=1)
    d = Job("d", 4, 1.0, arrival=1.0, priority=1)  # stopping c alone frees 2 slots of the 4 it needs: no stop
    r = simulate([c, e, d], 4, priority, preempt=True)
    assert r.stops == 0 and r.start["d"] == 10.0


def test_fair_share_factor_is_one_half_at_the_share():
    shares = {"a": 1, "b": 3}
    policy = fair_share(shares, then=fifo)
    q = [Job("x", 1, 1.0, team="a", arrival=0.0), Job("y", 1, 1.0, team="b", arrival=1.0)]
    assert [j.id for j in policy(q, 1, 0.0, {}, {"a": 50.0, "b": 50.0})] == ["y"]  # a used 50% for a share of 25%
    assert [j.id for j in policy(q, 1, 0.0, {}, {"a": 25.0, "b": 75.0})] == ["x"]  # both at 0.5: oldest first
    assert 2 ** -((25 / 100) / (1 / 4)) == 0.5


def test_usage_decays_with_the_half_life():
    """One slot held for a long time: usage tends to h / ln 2 slot-hours; after the job, it halves every h."""
    seen = {}

    def spy(queue, free, now=0.0, running=(), usage=None):
        seen[now] = dict(usage or {})
        return fifo(queue, free)

    jobs = [Job("a", 1, 100.0, team="a"), Job("b", 1, 1.0, team="b", arrival=100.0),
            Job("c", 1, 1.0, team="b", arrival=110.0)]
    simulate(jobs, 2, spy, halflife=10.0)
    assert seen[100.0]["a"] == pytest.approx(10 / math.log(2) * (1 - 0.5**10))
    assert seen[110.0]["a"] == pytest.approx(seen[100.0]["a"] * 0.5)


def test_strict_priority_order_and_starvation_by_a_deadline():
    hi = [Job(f"h{i}", 2, 1.0, arrival=0.5 * i, priority=1) for i in range(200)]
    lo = Job("lo", 4, 1.0, arrival=0.25)
    r = simulate(sorted(hi + [lo], key=lambda j: j.arrival), 4, priority, until=50.0)
    assert "lo" not in r.start
    r = simulate(sorted(hi + [lo], key=lambda j: j.arrival), 4, fifo, until=50.0)
    assert "lo" in r.start


def test_drf_on_its_papers_example():
    assert drf((9, 18), {"A": (1, 4), "B": (3, 1)}) == {"A": 3, "B": 2}
    got = drf_divisible((9, 18), {"A": (1, 4), "B": (3, 1)})
    assert got["A"] == pytest.approx(3.0) and got["B"] == pytest.approx(2.0)


def test_drf_divisible_gives_a_lone_user_the_rest():
    got = drf_divisible((10, 10), {"A": (1, 1), "B": (1, 0)})
    assert got["A"] == pytest.approx(5.0) and got["B"] == pytest.approx(5.0)


def test_workload_asks_for_exactly_its_load_and_is_seeded():
    jobs = workload(seed=3, n=500, slots=64, load=0.7)
    assert offered(jobs, 64) == pytest.approx(0.7, rel=1e-3)
    assert jobs == workload(seed=3, n=500, slots=64, load=0.7)
    assert jobs != workload(seed=4, n=500, slots=64, load=0.7)
    assert max(j.runtime for j in jobs) <= 7 * DAY


def test_a_job_larger_than_the_machine_is_refused():
    with pytest.raises(AssertionError):
        simulate([Job("x", 9, 1.0)], 8)
    with pytest.raises(AssertionError):
        simulate([Job("x", 24, 1.0)], 16, node=8)
    assert simulate([Job("x", 12, 1.0)], 16, node=8).start["x"] == 0.0  # two whole nodes


def test_mutant_backfill_without_limits_is_caught(monkeypatch):
    """A backfill that uses the true runtimes, which no scheduler knows, would make the estimate sweep flat."""
    jobs = workload(seed=0, n=400, slots=64, load=0.9)
    asked = [replace(j, requested=7 * DAY) for j in jobs]
    honest = simulate(asked, 64, backfill)
    monkeypatch.setattr(schedsim.Job, "limit", property(lambda self: self.runtime))
    cheat = simulate(asked, 64, backfill)
    assert sum(cheat.wait(j) for j in asked) < sum(honest.wait(j) for j in asked)


def test_policy_partial_with_backfill_runs():
    jobs = small(1)
    r = simulate(jobs, 8, partial(priority, then=backfill))
    assert set(r.end) == {j.id for j in jobs}
