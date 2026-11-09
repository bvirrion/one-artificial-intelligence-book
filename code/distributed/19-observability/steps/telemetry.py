"""Chapter 19's telemetry, small enough to read: structured log lines, three kinds of metric, spans in the Chrome trace
event format, and an estimate of the offset between two clocks."""
import bisect
import json
import math
import time
from contextlib import contextmanager


def log_line(**fields):
    """One event as one line of JSON: a program can read it back without guessing at a format."""
    return json.dumps(fields, separators=(",", ":")) + "\n"


class Counter:
    def __init__(self):
        self.value = 0

    def add(self, n=1):
        self.value += n


class Gauge:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class Histogram:
    """Counts per fixed bucket: bucket i holds the values in (bounds[i - 1], bounds[i]], the last one all above."""

    def __init__(self, bounds):
        self.bounds, self.counts, self.n = list(bounds), [0] * (len(bounds) + 1), 0

    def observe(self, value):
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.n += 1

    def merge(self, other):
        """The histogram of the pooled values: add the counts, bucket by bucket."""
        assert other.bounds == self.bounds, "only histograms with the same buckets merge"
        out = Histogram(self.bounds)
        out.counts = [a + b for a, b in zip(self.counts, other.counts, strict=True)]
        out.n = self.n + other.n
        return out

    def quantile(self, q):
        """The upper bound of the bucket that holds the value of rank ceil(q n): right to within one bucket."""
        rank, seen = max(1, math.ceil(q * self.n)), 0
        for i, count in enumerate(self.counts):
            seen += count
            if seen >= rank:
                return self.bounds[i] if i < len(self.bounds) else math.inf
        raise ValueError("empty histogram")


class Tracer:
    """Spans for one rank, as Chrome trace events: a name, a start and a duration in microseconds."""

    def __init__(self, rank, clock=time.perf_counter):
        self.rank, self.clock, self.events = rank, clock, []

    @contextmanager
    def span(self, name, step):
        start = self.clock()
        yield
        end = self.clock()
        self.events.append({"name": name, "ph": "X", "pid": 0, "tid": self.rank, "ts": start * 1e6,
                            "dur": (end - start) * 1e6, "args": {"step": step}})

    def dump(self, path):
        with open(path, "w") as f:
            json.dump({"traceEvents": self.events}, f)


def offset(t0, t1, t2, t3):
    """NTP's estimate from one exchange: we send at t0 (our clock), they receive at t1 and reply at t2 (their clock),
    we receive at t3. Returns their clock minus ours, and a bound on the error: half the time spent on the wire."""
    return ((t1 - t0) + (t2 - t3)) / 2, ((t3 - t0) - (t2 - t1)) / 2
