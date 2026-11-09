"""A serving simulator for Book 10: the scheduling loop of lab.pyengine on a virtual clock, with a fitted service time.

    cost = fit_cost([(1, 1.3e-3), (8, 1.9e-3), (32, 4.1e-3)])     # (batch, seconds per decode step)
    records = simulate(trace, Continuous(), cost, slots=16)
    latency_report(records, ttft_slo=0.5)

The service-time model: a decode step over B running sequences holding C tokens of context in all takes
t_a + t_b B + per_ctx C seconds; a prefill of n prompt tokens takes t_a + prefill_per_token n. A prefill writes the
request's first token, each decode step one more token per running sequence. Schedulers decide how many to admit,
first come first served: StaticBatch admits when nothing runs, Continuous whenever a slot is free; a scheduler with a
choose method also decides whom (Book 10 ch. 11). The same scheduler objects drive lab.pyengine.PyEngine, so a
simulated run and a real one differ only in where the time comes from.

fleet() runs many such workers on one clock behind a router (Book 10 ch. 14): router.route(req, workers, now) names
the worker for each arrival; a worker may keep a prefix cache of block hashes and hold one model at a time.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Cost:
    t_a: float
    t_b: float
    per_ctx: float = 0.0
    prefill_per_token: float = 0.0

    def step(self, batch, context=0):
        return self.t_a + self.t_b * batch + self.per_ctx * context

    def prefill(self, n):
        return self.t_a + self.prefill_per_token * n


@dataclass
class Record:
    index: int
    arrival: float
    start: float = 0.0  # admitted: its prefill begins
    first: float = 0.0  # its first token
    done: float = 0.0  # its last token
    prompt: int = 0
    output: int = 0
    tenant: int = 0
    times: list = field(default_factory=list)  # every token's time, the first included
    tokens: list = field(default_factory=list)  # the ids written, when a real engine ran it
    worker: int = 0  # the worker that served it, in a fleet
    cached: int = 0  # prompt tokens its worker's prefix cache already held, in a fleet


class StaticBatch:
    """Admit up to slots waiting requests at once, and then nobody until the whole batch has finished."""

    def admit(self, waiting, running, slots):
        return min(slots, len(waiting)) if running == 0 else 0


class Continuous:
    """Iteration-level scheduling: admit waiting requests into any free slot before every step."""

    def admit(self, waiting, running, slots):
        return min(slots - running, len(waiting))


def fit_cost(points, prefill=()) -> Cost:
    """Least squares. points: (batch, seconds) pairs, or (batch, context, seconds) triples to fit per_ctx as well;
    prefill: (prompt tokens, seconds) pairs, whose slope is prefill_per_token (t_a is the decode fit's)."""
    rows = np.array(points, dtype=float)
    x = np.column_stack([np.ones(len(rows)), rows[:, :-1]])
    coef = np.linalg.lstsq(x, rows[:, -1], rcond=None)[0]
    t_a, t_b = coef[0], coef[1]
    per_ctx = coef[2] if rows.shape[1] == 3 else 0.0
    slope = 0.0
    if len(prefill):
        p = np.array(prefill, dtype=float)
        slope = float(np.sum((p[:, 1] - t_a) * p[:, 0]) / np.sum(p[:, 0] ** 2))
    return Cost(float(t_a), float(t_b), float(per_ctx), slope)


def simulate(trace, scheduler, cost, slots, *, kv_limit=None, chunk=None, until=None) -> list:
    """Every request of the trace through the scheduling loop on a virtual clock; records in trace order.
    kv_limit: tokens of KV memory; a request reserves prompt + output at admission and waits while they do not fit.
    chunk: if set, a prompt is prefilled in pieces, at most chunk prompt tokens per step in all, inside the decode step
    of the running requests, which then costs step(B, C) + prefill_per_token x those tokens.
    until: if set, TimeoutError when the clock passes it with requests still waiting.
    A scheduler may also define arrive(waiting, trace, i), called as request i joins the queue; choose(waiting, trace,
    now) -> the position in waiting of the request to admit next; and charge(tenant, input_tokens, output_tokens),
    called at each admission (the prompt and the first token) and for every later token written."""
    order = sorted(range(len(trace)), key=lambda i: trace[i].t)
    records = [Record(i, r.t, prompt=r.prompt, output=r.output, tenant=r.tenant) for i, r in enumerate(trace)]
    waiting, running, now, nxt, reserved = deque(), [], 0.0, 0, 0
    choose, charge, arrive = (getattr(scheduler, h, None) for h in ("choose", "charge", "arrive"))
    prefilling = deque()  # [record, prompt tokens still to prefill], when chunk is set
    while nxt < len(order) or waiting or running or prefilling:
        if until is not None and now > until and waiting:
            oldest = min(trace[i].t for i in waiting)
            raise TimeoutError(f"{len(waiting)} requests still waiting at {until:g} s, the oldest since {oldest:.1f} s")
        while nxt < len(order) and trace[order[nxt]].t <= now:
            if arrive is not None:
                arrive(waiting, trace, order[nxt])
            waiting.append(order[nxt])
            nxt += 1
        admitted = 0
        for _ in range(scheduler.admit(waiting, len(running) + len(prefilling), slots)):
            if choose is not None:
                k = choose(waiting, trace, now)
                waiting.rotate(-k)
                first = waiting.popleft()
                waiting.rotate(k)
                waiting.appendleft(first)
            r = trace[waiting[0]]
            if kv_limit is not None and reserved + r.prompt + r.output > kv_limit:
                break
            rec = records[waiting.popleft()]
            reserved += r.prompt + r.output
            rec.start = now
            if charge is not None:
                charge(rec.tenant, r.prompt, 1)  # the prompt, and the first token its prefill writes
            if chunk is not None:
                prefilling.append([rec, r.prompt])
                admitted += 1
                continue
            now += cost.prefill(r.prompt)
            rec.first = now
            rec.times.append(now)
            running.append(rec)
            admitted += 1
        finished = [rec for rec in running if len(rec.times) >= rec.output]
        pieces, budget = [], chunk or 0
        while prefilling and budget > 0:  # chunked prefill: prompt tokens ride along with this step
            take = min(budget, prefilling[0][1])
            prefilling[0][1] -= take
            budget -= take
            pieces.append(prefilling[0][0] if prefilling[0][1] == 0 else None)
            if prefilling[0][1] == 0:
                prefilling.popleft()
        busy = [rec for rec in running if len(rec.times) < rec.output]
        if busy or pieces:
            if pieces:
                now += cost.step(len(busy), sum(rec.prompt + len(rec.times) for rec in busy)) \
                    + cost.prefill_per_token * ((chunk or 0) - budget)
            else:
                now += cost.step(len(busy), sum(rec.prompt + len(rec.times) for rec in busy))
            for rec in busy:
                rec.times.append(now)
                if charge is not None:
                    charge(rec.tenant, 0, 1)
            for rec in (p for p in pieces if p is not None):
                rec.first = now
                rec.times.append(now)
                running.append(rec)
            finished = [rec for rec in running if len(rec.times) >= rec.output]
        for rec in finished:
            rec.done = rec.times[-1]
            running.remove(rec)
            reserved -= rec.prompt + rec.output
        if not running and not prefilling and not admitted and not finished:
            if nxt < len(order):
                now = max(now, trace[order[nxt]].t)
            elif waiting:
                raise RuntimeError(f"request {waiting[0]} is never admitted (kv_limit {kv_limit})")
    return records


class Worker:
    """One continuous-batching worker of a fleet: the loop of simulate without chunks, as a state a router can read.
    load is the requests it holds, waiting or running; cache the block hashes it keeps, oldest use first."""

    def __init__(self, index, trace, records, cost, slots, kv_limit, cache_blocks, model):
        self.index, self.trace, self.records, self.cost, self.slots = index, trace, records, cost, slots
        self.kv_limit, self.cache_blocks, self.model = kv_limit, cache_blocks, model
        self.waiting, self.running, self.cache, self.now, self.reserved = deque(), [], OrderedDict(), 0.0, 0

    @property
    def load(self):
        return len(self.waiting) + len(self.running)

    def found(self, req):
        """Leading blocks of the request's prefix already in this worker's cache."""
        n = 0
        while n < len(req.prefix) and req.prefix[n] in self.cache:
            n += 1
        return n

    def step(self):
        """One iteration at self.now: admit into free slots (each prefill advances the clock), then one decode step."""
        from lab.trace import BLOCK
        admitted = 0
        while self.waiting and len(self.running) < self.slots:
            r = self.trace[self.waiting[0]]
            if self.kv_limit is not None and self.reserved + r.prompt + r.output > self.kv_limit:
                break
            rec = self.records[self.waiting.popleft()]
            self.reserved += r.prompt + r.output
            rec.start, rec.worker = self.now, self.index
            if self.cache_blocks:
                rec.cached = self.found(r) * BLOCK
                for h in r.prefix:
                    self.cache[h] = True
                    self.cache.move_to_end(h)
                while len(self.cache) > self.cache_blocks:
                    self.cache.popitem(last=False)
            self.now += self.cost.prefill(max(1, r.prompt - rec.cached))
            rec.first = self.now
            rec.times.append(self.now)
            self.running.append(rec)
            admitted += 1
        busy = [rec for rec in self.running if len(rec.times) < rec.output]
        if busy:
            self.now += self.cost.step(len(busy), sum(rec.prompt + len(rec.times) for rec in busy))
            for rec in busy:
                rec.times.append(self.now)
        for rec in [rec for rec in self.running if len(rec.times) >= rec.output]:
            rec.done = rec.times[-1]
            self.running.remove(rec)
            self.reserved -= rec.prompt + rec.output
        if not admitted and not busy and self.waiting:
            raise RuntimeError(f"request {self.waiting[0]} is never admitted on worker {self.index}")


def fleet(trace, router, cost, workers, slots, *, kv_limit=None, cache_blocks=0, models=None, swap=0.0) -> list:
    """Every request of the trace through workers continuous-batching workers on one virtual clock; records in trace
    order. Each arrival goes where router.route(req, workers, now) says, seeing every worker as of its current step.
    cache_blocks: each worker's prefix cache, in blocks of lab.trace.BLOCK tokens, least recently used out; a prompt's
    leading cached blocks are not prefilled. models: the model each worker holds at the start; a request's tenant is
    its model, and a request sent to an idle worker holding another model first waits swap seconds while it loads."""
    order = sorted(range(len(trace)), key=lambda i: trace[i].t)
    records = [Record(i, r.t, prompt=r.prompt, output=r.output, tenant=r.tenant) for i, r in enumerate(trace)]
    pool = [Worker(k, trace, records, cost, slots, kv_limit, cache_blocks, models[k] if models else None)
            for k in range(workers)]
    nxt = 0
    while True:
        busy = [w for w in pool if w.load]
        soonest = min(busy, key=lambda w: w.now) if busy else None
        if nxt < len(order) and (soonest is None or trace[order[nxt]].t <= soonest.now):
            req = trace[order[nxt]]
            w = pool[router.route(req, pool, req.t)]
            if not w.load:
                w.now = max(w.now, req.t)
            if models is not None and w.model != req.tenant:
                if w.load:
                    raise RuntimeError(f"worker {w.index} holds model {w.model} and is busy: model {req.tenant} sent")
                w.model, w.now = req.tenant, w.now + swap
            w.waiting.append(order[nxt])
            nxt += 1
        elif soonest is not None:
            soonest.step()
        else:
            return records


def latency_report(records, *, ttft_slo=None, itl_slo=None) -> dict:
    """Throughput, quantiles of TTFT, ITL and end-to-end latency, mean slots busy, and goodput: requests per second
    whose TTFT is at most ttft_slo and whose mean inter-token latency is at most itl_slo (either may be None)."""
    span = max(r.done for r in records) - min(r.arrival for r in records)
    ttft = np.array([r.first - r.arrival for r in records])
    gaps = [np.diff(r.times) for r in records if len(r.times) > 1]
    itl = np.concatenate(gaps) if gaps else np.zeros(1)
    mean_itl = np.array([(r.done - r.first) / (len(r.times) - 1) if len(r.times) > 1 else 0.0 for r in records])
    good = np.ones(len(records), dtype=bool)
    if ttft_slo is not None:
        good &= ttft <= ttft_slo
    if itl_slo is not None:
        good &= mean_itl <= itl_slo
    q = (50, 90, 99)
    return {"requests": len(records), "span": span, "tokens_per_s": sum(len(r.times) for r in records) / span,
            "ttft": dict(zip(q, np.percentile(ttft, q), strict=True)),
            "itl": dict(zip(q, np.percentile(itl, q), strict=True)),
            "e2e": dict(zip(q, np.percentile([r.done - r.arrival for r in records], q), strict=True)),
            "busy_slots": sum(r.done - r.start for r in records) / span,
            "met": float(good.mean()), "goodput": float(good.sum() / span)}
