"""A cluster whose machines fail, a gang job that saves, and the policies that decide when it saves (Book 8 ch. 21).
Simulated time, in hours; nothing runs. The event loop is the heap and clock of lab/schedsim.py, made a class.

The job needs all n machines for `work` hours of computing. It works in segments: `period` hours of work, then a
save. A failure of any machine stops it: the work since the last save it can use is lost, a restart takes `restart`
hours, and the job goes on from that save. A failed machine is replaced by a new one at once, unless spares and a
repair time are given, in which case it goes to repair and a free spare takes its place, or the job waits for the
first machine to come back from repair.
Failures during a restart or a wait are absorbed: the machine is replaced and the job is not stopped again, which is
the assumption of chapter 14's exact formula.

Mechanisms, each off by default: Weibull lifetimes (`shape` below 1: new machines fail early); racks whose failure
takes all their machines at once (`rack`, `correlated`); bad machines that fail `bad_factor` times as often (`bad`);
failures that destroy the machine's local storage (`hard`), which only a remote save survives; spares and repair.
"""
import heapq
import math
import random
from dataclasses import dataclass, field

FAIL, RACK, SEGMENT, RESTARTED = "fail", "rack", "segment", "restarted"


class Clock:
    """Events in time order; at the same time, by `order` (failures first), then in the order they were added."""

    def __init__(self, limit=5_000_000):
        self.now, self.heap, self.added, self.handled, self.limit = 0.0, [], 0, 0, limit

    def at(self, time, kind, data=None, order=1):
        assert time >= self.now, f"an event in the past: {kind} at {time} < {self.now}"
        heapq.heappush(self.heap, (time, order, self.added, kind, data))
        self.added += 1

    def next(self):
        self.handled += 1
        if self.handled > self.limit:
            raise RuntimeError(f"the clock is stuck at {self.now:.6g} h after {self.limit:,} events")
        self.now, _, _, kind, data = heapq.heappop(self.heap)
        return kind, data


@dataclass
class Machines:
    n: int
    mean: float  # mean lifetime of one machine, hours
    shape: float = 1.0  # Weibull shape: 1 is exponential; below 1, the failure rate falls with age
    rack: int = 0  # machines per rack; 0: no racks
    correlated: float = 0.0  # the share of each machine's failures that are failures of its whole rack
    bad: int = 0  # machines 0 .. bad - 1 fail bad_factor times as often
    bad_factor: float = 10.0
    hard: float = 1.0  # the share of failures that destroy the machine's local storage
    spares: int | None = None  # None: a new machine is always ready
    repair: float = 0.0  # hours to repair a failed machine, when spares is not None

    def lifetime(self, rng, bad=False):
        mean = self.mean / (1 - self.correlated) / (self.bad_factor if bad else 1)
        return rng.weibullvariate(mean / math.gamma(1 + 1 / self.shape), self.shape)


@dataclass
class Job:
    work: float  # hours of work
    save: float  # hours a save takes (a remote save, for two-level policies)
    restart: float = 0.0  # hours a restart takes
    local: float = 0.0  # hours a local save takes, for two-level policies


@dataclass
class Result:
    wall: float = 0.0
    work: float = 0.0
    saving: float = 0.0  # hours spent in saves that completed
    redone: float = 0.0  # hours of work and saving lost to failures
    restarting: float = 0.0
    waiting: float = 0.0  # hours waiting for a machine
    stops: int = 0  # failures that stopped the job
    failures: int = 0  # machine failures, including those absorbed
    cordoned: int = 0
    events: int = 0
    log: list = field(default_factory=list)  # (time, what), if asked for

    @property
    def overhead(self):
        return self.wall / self.work - 1


def fixed(period):
    """Save every `period` hours of work, always remotely."""
    return lambda done, saves: (period, "remote")


def young(save, mtbf):
    """Young's interval: sqrt(2 C M)."""
    return fixed(math.sqrt(2 * save * mtbf))


def two_level(local_period, every):
    """A local save every `local_period` hours of work, and every `every`-th save remote."""
    return lambda done, saves: (local_period, "remote" if (saves + 1) % every == 0 else "local")


def simulate(machines, job, policy, seed=0, cordon=None, log=False, limit=5_000_000):
    """Run the job to the end; `cordon` = k retires a machine at its k-th failure and puts a new one in its place.
    Each machine draws from its own random stream, so two policies run with one seed meet the same failures."""
    clock, out = Clock(limit), Result(work=job.work)
    rngs = [random.Random(seed * 1_000_003 + i) for i in range(machines.n)]
    racks = random.Random(seed * 1_000_003 - 1)
    count, bad = [0] * machines.n, [i < machines.bad for i in range(machines.n)]
    version = [0] * machines.n  # a machine replaced by its rack's failure leaves a stale FAIL event behind
    for i in range(machines.n):
        clock.at(machines.lifetime(rngs[i], bad[i]), FAIL, (i, 0), order=0)
    if machines.rack and machines.correlated:
        for r in range(machines.n // machines.rack):
            clock.at(racks.expovariate(machines.correlated / machines.mean), RACK, r, order=0)
    spares, back = machines.spares, []  # free spares, and a heap of the times machines come back from repair
    job_state = {"remote": 0.0, "local": 0.0, "saves": 0, "epoch": 0, "start": 0.0, "running": False}

    def begin():
        period, level = policy(job_state["local"], job_state["saves"])
        w = min(period, job.work - job_state["local"])
        cost = job.local if level == "local" else job.save
        job_state.update(start=clock.now, running=True, w=w, cost=cost, level=level, epoch=job_state["epoch"] + 1)
        clock.at(clock.now + w + cost, SEGMENT, job_state["epoch"])

    def replace(i):
        """Machine i has failed: retire it if cordoned; a new machine or a free spare takes its place, or the job
        waits for the first machine back from repair. Returns the hours the job must wait."""
        nonlocal spares
        count[i] += 1
        out.failures += 1
        version[i] += 1
        if cordon and count[i] >= cordon:
            out.cordoned += 1
            count[i], bad[i] = 0, False  # a new, ordinary machine takes the slot
        wait = 0.0
        if spares is not None:
            while back and back[0] <= clock.now:  # machines repaired since the last failure are free again
                heapq.heappop(back)
                spares += 1
            heapq.heappush(back, clock.now + machines.repair)  # the failed machine goes to repair
            if spares > 0:
                spares -= 1
            else:  # the job waits for the first machine back, and takes it
                wait = heapq.heappop(back) - clock.now
        clock.at(clock.now + wait + machines.lifetime(rngs[i], bad[i]), FAIL, (i, version[i]), order=0)
        return wait

    begin()
    while True:
        kind, data = clock.next()
        if kind == FAIL and data[1] != version[data[0]]:
            continue
        if kind in (FAIL, RACK):
            if kind == FAIL:
                hit, hard = [data[0]], rngs[data[0]].random() < machines.hard
            else:
                hit, hard = list(range(data * machines.rack, (data + 1) * machines.rack)), True
                clock.at(clock.now + racks.expovariate(machines.correlated / machines.mean), RACK, data, order=0)
            stopped = job_state["running"]
            if stopped:  # the work since the last save it can use is lost
                out.stops += 1
                out.redone += clock.now - job_state["start"]
                if hard:  # the local saves died with the machine
                    out.redone += job_state["local"] - job_state["remote"]
                    job_state["local"] = job_state["remote"]
                job_state.update(running=False, epoch=job_state["epoch"] + 1)
            wait = max(replace(i) for i in hit)
            if stopped:
                out.waiting += wait
                out.restarting += job.restart
                clock.at(clock.now + wait + job.restart, RESTARTED, job_state["epoch"])
            if log:
                out.log.append((clock.now, f"{kind} {data}" + (" stops the job" if stopped else "")))
        elif kind == RESTARTED and data == job_state["epoch"]:
            begin()
        elif kind == SEGMENT and data == job_state["epoch"]:
            out.saving += job_state["cost"]
            job_state["saves"] += 1
            job_state["local"] += job_state["w"]
            if job_state["level"] == "remote":
                job_state["remote"] = job_state["local"]
            if job_state["local"] >= job.work - 1e-9:
                out.wall, out.events = clock.now, clock.handled
                return out
            begin()


def exact_overhead(period, save, mtbf, restart=0.0):
    """Chapter 14: segments of period + save hours under failures at rate 1/mtbf, restarts immune to failures."""
    return (mtbf + restart) * math.expm1((period + save) / mtbf) / period - 1
