import math

import numpy as np
from lab.servesim import Cost, fleet
from lab.trace import varying_trace

GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
SLOTS, MOST, TTFT_SLO = 32, 16, 0.450
MINUTES = 40  # a day's shape in 40 minutes: 3 requests a second at the ends, 30 in the middle


def rate(t):
    return 3 + 27 * (1 - math.cos(2 * math.pi * t / (MINUTES * 60))) / 2


TRACE = varying_trace(rate, MINUTES * 60, "chat", "chat", seed=1)


class Autoscaler:
    """A router that also sizes the fleet: every period seconds it reads a signal and sets a
    target; new workers serve after lag seconds; a worker scaled away takes no new request and
    finishes what it holds."""

    def __init__(self, period=10.0, lag=0.0, start=1):
        self.period, self.lag, self.checked = period, lag, 0.0  # first look after one period
        self.ready = {k: 0.0 for k in range(start)}  # worker -> when it serves
        self.launches = 0
        self.log = []  # (time, workers paid for, workers serving)

    def target(self, pool, serving):
        """The busy meter: the share of serving workers holding any request, kept at 60 %."""
        busy = sum(1 for k in serving if pool[k].load) / len(serving)
        return math.ceil(len(serving) * busy / 0.6)

    def route(self, req, pool, now):
        if now - self.checked >= self.period:
            self.checked = now
            serving = [k for k, t in self.ready.items() if t <= now]
            want = min(MOST, max(1, self.target(pool, serving)))
            free = [k for k in range(MOST) if k not in self.ready]
            for k in free[:max(0, want - len(self.ready))]:
                self.ready[k] = self.launch(now)
            pending = [k for k in self.ready if k not in serving]
            idle_first = pending + sorted(serving, key=lambda k: pool[k].load)
            for k in idle_first[:max(0, len(self.ready) - want)]:
                self.release(self.ready.pop(k) <= now)  # launches go first; want >= 1 serve
            serves = sum(1 for t in self.ready.values() if t <= now)
            self.log.append((now, self.paid(), serves))
        serving = [k for k, t in self.ready.items() if t <= now]
        return min(serving, key=lambda k: pool[k].load)

    def launch(self, now):
        """When a worker asked for now serves."""
        self.launches += 1
        return now + self.lag

    def release(self, loaded):
        """A worker scaled away, or a launch cancelled (loaded says which): here, let go."""

    def paid(self):
        """Workers paid for: serving or starting (one scaled away is free once told)."""
        return len(self.ready)


class QueueScaler(Autoscaler):
    """Scale on the requests held, waiting or running: half the slots each, below the knee."""

    def target(self, pool, serving):
        return math.ceil(sum(pool[k].load for k in serving) / (SLOTS / 2))


def run(scaler, trace=TRACE):
    records = fleet(trace, scaler, GPU, MOST, SLOTS)
    log = np.array(scaler.log)
    print("minutes  demand/s  workers  TTFT p99 (s)")
    for m in range(0, MINUTES, 5):
        now = [r for r in records if m * 60 <= r.arrival < (m + 5) * 60]
        held = log[(log[:, 0] >= m * 60) & (log[:, 0] < (m + 5) * 60), 1].mean()
        ttft = np.percentile([r.first - r.arrival for r in now], 99)
        print(f"{m:3}-{m + 5:<3} {len(now) / 300:8.1f} {held:8.1f} {ttft:13.3f}")
    paid = float(np.sum(np.diff(log[:, 0], append=MINUTES * 60) * log[:, 1])) / 3600
    late = np.mean([r.first - r.arrival > TTFT_SLO for r in records])
    print(f"{len(records):,} requests, {paid:.1f} worker-hours,"
          f" TTFT above {TTFT_SLO} s: {late:.2%}")


def spike(t):
    """5 requests a second, and four times that from minute 10 to minute 20."""
    return 20.0 if 600 <= t < 1200 else 5.0


SPIKE = varying_trace(spike, MINUTES * 60, "chat", "chat", seed=2)


def measure(scaler, trace=SPIKE):
    """Each request late or not, and the worker-hours paid."""
    records = fleet(trace, scaler, GPU, MOST, SLOTS)
    log = np.array(scaler.log)
    paid = float(np.sum(np.diff(log[:, 0], append=MINUTES * 60) * log[:, 1])) / 3600
    return np.array([r.first - r.arrival > TTFT_SLO for r in records]), paid


def summary(scaler, label):
    late, paid = measure(scaler)
    during = np.array([600 <= r.t < 1200 for r in SPIKE])
    print(f"{label:5} {late[~during].mean():15.1%} {late[during].mean():14.1%}"
          f" {scaler.launches:9} {paid:13.2f}")


class WarmScaler(QueueScaler):
    """Keeps warm workers loaded and idle: a scale-up takes one at once and starts a
    replacement; a loaded worker scaled away goes back to the pool instead of a replacement."""

    def __init__(self, warm, **kw):
        super().__init__(**kw)
        self.size, self.warm, self.refills = warm, warm, []

    def launch(self, now):
        self.warm += len([t for t in self.refills if t <= now])
        self.refills = [t for t in self.refills if t > now]
        if not self.warm:
            return super().launch(now)
        self.warm -= 1
        self.refills.append(super().launch(now))
        return now

    def release(self, loaded):
        if loaded and self.warm + len(self.refills) >= self.size and self.refills:
            self.refills.pop()
        if loaded and self.warm + len(self.refills) < self.size:
            self.warm += 1

    def paid(self):
        return len(self.ready) + self.warm + len(self.refills)


print("warm  late, outside  late, in spike  launches  worker-hours   (lag 5 minutes)")
for warm in (0, 1, 2, 3, 4):
    summary(WarmScaler(warm, lag=300), warm)
