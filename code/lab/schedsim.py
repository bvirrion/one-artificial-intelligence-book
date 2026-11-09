"""A scheduler's queue as a discrete-event simulation (Book 8 ch. 15 in a first small form, taught in ch. 17): jobs ask
for a number of slots for a time, and a policy decides, at each moment when something happens, which waiting jobs
start. Simulated time, in hours; nothing runs.

Policies take (queue, free, now, running, usage) and return the jobs to start now, in order:
- fifo starts jobs from the head of the queue for as long as each fits; the first that does not fit blocks the rest;
- greedy starts every job that fits, in queue order, so that small jobs overtake a large one;
- backfill (EASY) is fifo, and then lets a later job start if it does not delay the head of the queue past the time
  at which the head could start, computed from the time limits the jobs asked for;
- priority and fair_share are orders of the queue, given to fifo or backfill.
simulate(..., preempt=True) also stops lower-priority jobs to start a higher-priority one; a stopped job loses its
work since its last save, or saves it if the grace period is long enough, and goes back to the queue.
"""
import heapq
import math
import random
from dataclasses import dataclass, field

DAY = 24.0  # hours


@dataclass
class Job:
    id: str
    size: int  # slots
    runtime: float  # how long it really runs
    requested: float | None = None  # the time limit it asked for; None: its runtime
    team: str = ""
    arrival: float = 0.0
    priority: int = 0
    useful: float = 1.0  # the share of its running time that does work: 1 minus its stalls
    every: float | None = None  # time between its saves; None: it never saves, and a stopped job starts over
    save: float = 0.0  # how long one save takes

    @property
    def limit(self):
        return self.runtime if self.requested is None else self.requested


@dataclass
class Result:
    start: dict = field(default_factory=dict)  # job id -> start time (the last one, for a job stopped and restarted)
    end: dict = field(default_factory=dict)  # job id -> end time
    first: dict = field(default_factory=dict)  # job id -> first start time
    slots: int = 0
    window: float = 0.0  # the rates below are over [0, window]
    allocated: float = 0.0  # slot-hours held by jobs in the window
    useful: float = 0.0  # slot-hours of work kept
    lost: float = 0.0  # slot-hours held by stopped jobs and not kept: work redone, and the time spent saving
    idle: dict = field(default_factory=dict)  # team -> slot-hours held by its running jobs and not used: stalls
    stops: int = 0
    blocked: float = 0.0  # hours in which the head of the queue waited with enough free slots in total
    ran: dict = field(default_factory=dict)  # team -> hours its jobs ran, summed over jobs (not slots)

    def wait(self, job):
        return self.first.get(job.id, self.start[job.id]) - job.arrival

    @property
    def allocation_rate(self):
        return self.allocated / (self.slots * self.window)

    @property
    def utilisation(self):
        return self.useful / (self.slots * self.window)


class Free:
    """Free slots, node by node. A job of at most one node goes on one node; a larger one takes whole free nodes.
    fit "first" takes the first node with room, "best" the fullest node with room, both of which keep whole nodes
    free; "spread" the emptiest, which balances the load and leaves fragments everywhere."""

    def __init__(self, nodes, node=None, fit="first"):
        self.free = [nodes] if isinstance(nodes, int) else list(nodes)
        self.node = node or max(self.free)
        self.fit = fit

    @classmethod
    def of(cls, free):
        return Free(free) if isinstance(free, int) else free.copy()

    def copy(self):
        return Free(self.free, self.node, self.fit)

    @property
    def total(self):
        return sum(self.free)

    def place(self, job):
        if job.size <= self.node:
            room = [i for i, f in enumerate(self.free) if f >= job.size]
            if not room:
                return None
            if self.fit == "best":
                i = min(room, key=lambda i: (self.free[i], i))
            elif self.fit == "spread":
                i = min(room, key=lambda i: (-self.free[i], i))
            else:
                i = room[0]
            return ((i, job.size),)
        whole, k = [i for i, f in enumerate(self.free) if f == self.node], -(-job.size // self.node)
        return tuple((i, self.node) for i in whole[:k]) if len(whole) >= k else None

    def fits(self, job):
        return self.place(job) is not None

    def take(self, job):
        where = self.place(job)
        self.hold(where)
        return where

    def hold(self, where):
        for i, n in where:
            self.free[i] -= n

    def give(self, where):
        for i, n in where:
            self.free[i] += n


@dataclass
class Run:
    job: Job
    start: float
    where: tuple
    done: float = 0.0  # work already kept when this run started
    ends_by: float = 0.0  # when the scheduler expects it to end, from the time limit
    leaving: float | None = None  # set when stopped: the time its slots come free


def ordered(queue, key):
    return sorted(queue, key=key) if key else list(queue)


def fifo(queue, free, now=0.0, running=(), usage=None, key=None):
    """The jobs of `queue` to start now: from the head, until the first that does not fit."""
    free, out = Free.of(free), []
    for job in ordered(queue, key):
        if not free.fits(job):
            break
        free.take(job)
        out.append(job)
    return out


def greedy(queue, free, now=0.0, running=(), usage=None, key=None):
    """Every job that fits, in queue order: a large job at the head is overtaken for as long as small ones fit."""
    free, out = Free.of(free), []
    for job in ordered(queue, key):
        if free.fits(job):
            free.take(job)
            out.append(job)
    return out


def shadow(head, free, ends):
    """The reservation of `head`: the first time it fits if the jobs of `ends`, (end, slots) pairs, end then."""
    free = free.copy()
    for t, where in sorted(ends, key=lambda e: e[0]):
        free.give(where)
        if free.fits(head):
            return t
    return math.inf


def backfill(queue, free, now=0.0, running=(), usage=None, key=None):
    """EASY backfill: fifo, then a later job may start if the head of the queue can still start at its reservation."""
    free, out, ends, jobs = Free.of(free), [], [], ordered(queue, key)
    for r in dict(running).values():
        ends.append((r.ends_by if r.leaving is None else r.leaving, r.where))
    n = 0
    while n < len(jobs) and free.fits(jobs[n]):
        out.append(jobs[n])
        ends.append((now + jobs[n].limit, free.take(jobs[n])))
        n += 1
    if n == len(jobs):
        return out
    head = jobs[n]
    reserve = shadow(head, free, ends)
    then = free.copy()  # the slots free at the reservation, if every running job ends by its limit
    for t, where in ends:
        if t <= reserve:
            then.give(where)
    for job in jobs[n + 1:]:
        where = free.place(job)
        if where is None:
            continue
        if now + job.limit > reserve:  # it would still hold its slots at the reservation: the head must fit around it
            after = then.copy()
            after.hold(where)
            if not after.fits(head):
                continue
            then = after
        free.hold(where)
        out.append(job)
    return out


def by_priority(job):
    return (-job.priority, job.arrival)


def priority(queue, free, now=0.0, running=(), usage=None, then=None):
    """Strict priority: the highest-priority job first, oldest first within a priority; fifo on that order."""
    return (then or fifo)(queue, free, now, running, usage, key=by_priority)


def fair_share(shares, then=None):
    """Order the queue by Slurm's classic fair-share factor 2^(-usage share / share), usage decayed by the engine."""
    total = sum(shares.values())

    def policy(queue, free, now=0.0, running=(), usage=None):
        used = sum((usage or {}).values()) or 1.0

        def factor(job):
            return 2.0 ** (-((usage or {}).get(job.team, 0.0) / used) / (shares[job.team] / total))

        return (then or backfill)(queue, free, now, running, usage, key=lambda j: (-factor(j), j.arrival))

    policy.shares = shares
    return policy


def simulate(jobs, slots, policy=fifo, node=None, fit="first", preempt=False, grace=0.0, until=None, window=None,
             halflife=7 * DAY):
    """Run the queue in simulated time; every job must fit the machine.

    slots: the machine's slots; node: slots per node (None: one pool). preempt: stop lower-priority jobs for a
    waiting job of higher priority. grace: the time a stopped job has to save before it is killed. until: stop the
    clock there. window: the end of the time over which rates are measured (default: the last arrival, or until).
    halflife: of the usage that fair share decays.
    """
    free = Free([node] * (slots // node), node, fit) if node else Free(slots, None, fit)
    assert all(free.fits(j) for j in jobs), "a job larger than the machine never starts"
    window = window or until or max((j.arrival for j in jobs), default=0.0) or 1.0
    events = [(j.arrival, 1, i, "arrive", None) for i, j in enumerate(jobs)]  # ends (0) before arrivals (1)
    heapq.heapify(events)
    index = {j.id: i for i, j in enumerate(jobs)}
    queue, running, kept, result = [], {}, {}, Result(slots=slots, window=window)
    usage, clock, seq = {}, 0.0, len(jobs)

    def account(run, close, work):
        """Close a run at `close`, having kept `work` hours of its job's work; spread both over the run."""
        span = close - run.start
        result.ran[run.job.team] = result.ran.get(run.job.team, 0.0) + span
        inside = max(0.0, min(close, window) - min(run.start, window))
        if span <= 0:
            return
        job, kept_share = run.job, work / span  # the share of the run's time whose work is kept
        result.allocated += job.size * inside
        result.useful += job.size * job.useful * kept_share * inside
        result.idle[job.team] = result.idle.get(job.team, 0.0) + job.size * (1 - job.useful) * kept_share * inside
        result.lost += job.size * (1 - kept_share) * inside

    def advance(to):
        nonlocal clock
        decay = 0.5 ** ((to - clock) / halflife)
        held = {}
        for r in running.values():
            held[r.job.team] = held.get(r.job.team, 0.0) + r.job.size
        for team in set(usage) | set(held):  # usage decays with the half-life; held slots add to it
            usage[team] = usage.get(team, 0.0) * decay + held.get(team, 0.0) * halflife / math.log(2) * (1 - decay)
        head = queue[0] if queue else None  # the oldest waiting job: the queue is kept in arrival order
        if head is not None and free.total >= head.size and not free.fits(head):
            result.blocked += max(0.0, min(to, window) - min(clock, window))
        clock = to

    def start(job, now):
        nonlocal seq
        done = kept.get(job.id, 0)  # an int 0, so that integer times stay integers
        run = Run(job, now, free.take(job), done, now + job.limit)
        running[job.id] = run
        result.start[job.id] = now
        result.first.setdefault(job.id, now)
        seq += 1
        heapq.heappush(events, (now + job.runtime - done, 0, seq, "end", run))

    def stop(run, now):
        """Stop `run` for a higher-priority job: it saves within the grace period if it can, else loses its work."""
        nonlocal seq
        job, ran = run.job, now - run.start
        saved = run.done + (math.floor(ran / job.every) * job.every if job.every else 0.0)
        hold = 0.0
        if job.every is not None and 0 < grace and job.save <= grace:
            saved, hold = run.done + ran, job.save
        elif grace:
            hold = grace
        result.stops += 1
        kept[job.id] = saved if job.every else 0.0
        run.leaving = now + hold
        account(run, now + hold, saved - run.done)
        seq += 1
        heapq.heappush(events, (run.leaving, 0, seq, "leave", run))

    def preempt_for(now):
        """Stop the newest lower-priority jobs until the first waiting job, in priority order, fits; if stopping all
        of them would not be enough, stop none. Only that job: stopping for another could free slots that the
        policy, keeping them for the first, would not use."""
        job = min(queue, key=by_priority)
        trial = free.copy()
        for r in running.values():
            if r.leaving is not None:
                trial.give(r.where)
        chosen = []
        for r in sorted((r for r in running.values() if r.leaving is None and r.job.priority < job.priority),
                        key=lambda r: (r.job.priority, -r.start)):
            if trial.fits(job):
                break
            trial.give(r.where)
            chosen.append(r)
        if chosen and trial.fits(job):
            for r in chosen:
                stop(r, now)

    while events and (until is None or events[0][0] <= until):
        now = events[0][0]
        advance(now)
        while events and events[0][0] == now:
            _, _, i, kind, run = heapq.heappop(events)
            if kind == "arrive":
                queue.append(jobs[i])
            elif kind == "end" and running.get(run.job.id) is run and run.leaving is None:
                free.give(run.where)
                del running[run.job.id]
                result.end[run.job.id] = now
                account(run, now, run.job.runtime - run.done)
            elif kind == "leave" and running.get(run.job.id) is run:
                free.give(run.where)
                del running[run.job.id]
                queue.append(run.job)
        queue.sort(key=lambda j: (j.arrival, index[j.id]))
        for job in policy(list(queue), free.copy(), now, dict(running), dict(usage)):
            queue.remove(job)
            start(job, now)
        if preempt and queue:
            preempt_for(now)
    if until is not None:
        advance(until)
        for run in running.values():
            if run.leaving is None:
                account(run, until, until - run.start)
    return result


def workload(seed, n, slots=64, load=0.9, teams=("a", "b", "c"), sizes=None, median=2.0, sigma=1.4, cap=7 * DAY):
    """n seeded jobs: sizes from `sizes` (slots: probability; default: mostly single slots, a few of half the machine),
    runtimes lognormal with the given median in hours, capped; Poisson arrivals, scaled so that the jobs ask for
    exactly `load` of the machine between the first arrival and the last; each job's team drawn from `teams`."""
    rng = random.Random(seed)
    sizes = sizes or {1: 0.50, 2: 0.15, 4: 0.12, 8: 0.12, 16: 0.06, 32: 0.05}
    drawn = []
    for _ in range(n):
        size = rng.choices(list(sizes), weights=list(sizes.values()))[0]
        runtime = round(min(cap, median * math.exp(sigma * rng.gauss(0.0, 1.0))), 4)
        drawn.append((size, runtime, rng.choice(teams), rng.expovariate(1.0)))
    span = sum(s * r for s, r, _, _ in drawn) / (load * slots)
    scale, t, jobs = span / sum(g for _, _, _, g in drawn), 0.0, []
    for i, (size, runtime, team, gap) in enumerate(drawn):
        t += gap * scale
        jobs.append(Job(f"j{i}", size, runtime, team=team, arrival=round(t, 4)))
    return jobs


def offered(jobs, slots):
    """The share of the machine the jobs ask for, between the first arrival and the last."""
    return sum(j.size * j.runtime for j in jobs) / (slots * (jobs[-1].arrival - 0.0))


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def drf(capacity, demands, limit=10**6):
    """Dominant resource fairness by progressive filling, one task at a time: the user with the smallest dominant
    share whose next task fits gets it. capacity: amounts per resource; demands: user -> per-task amounts.
    Returns user -> number of tasks."""
    used, tasks = [0.0] * len(capacity), {u: 0 for u in demands}
    share = {u: 0.0 for u in demands}
    for _ in range(limit):
        fits = [u for u, d in demands.items() if all(used[k] + d[k] <= capacity[k] + 1e-12 for k in range(len(d)))]
        if not fits:
            break
        u = min(fits, key=lambda u: (share[u], u))
        tasks[u] += 1
        used = [used[k] + demands[u][k] for k in range(len(capacity))]
        share[u] = max(tasks[u] * demands[u][k] / capacity[k] for k in range(len(capacity)))
    return tasks


def drf_divisible(capacity, demands):
    """Dominant resource fairness for divisible tasks, the paper's model: every user's dominant share rises at the
    same rate until a resource it uses runs out, and then stops. Returns user -> number of tasks, a float."""
    m, used, tasks = len(capacity), [0.0] * len(capacity), {u: 0.0 for u in demands}
    active = {u for u, d in demands.items() if any(d)}
    while active:
        # tasks per unit of dominant share, for each active user
        rate = {u: 1.0 / max(demands[u][k] / capacity[k] for k in range(m)) for u in active}
        room = [(capacity[k] - used[k]) / s for k in range(m) if (s := sum(rate[u] * demands[u][k] for u in active))]
        step = min(room)
        for u in active:
            tasks[u] += rate[u] * step
        used = [sum(tasks[u] * demands[u][k] for u in demands) for k in range(m)]
        full = {k for k in range(m) if used[k] >= capacity[k] * (1 - 1e-12)}
        active = {u for u in active if not any(demands[u][k] > 0 for k in full)}
    return tasks
