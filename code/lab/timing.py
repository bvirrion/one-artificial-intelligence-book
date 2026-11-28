"""Timing on this machine, as Book 7 ch. 1 and 7 teach it: warm up, repeat, report quantiles, interleave comparisons.

    from lab.timing import measure, interleave, ratio_interval, profile_table
    t = measure(step, repeat=30, warmup=5)          # Timing: t.median, t.q10, t.q90, t.first (the first call, alone)
    runs = interleave({"a": f, "b": g}, rounds=7)   # blocks a b a b ..., so a drift of the machine hits both
    ratio_interval(runs["a"], runs["b"])            # (median of b/a over rounds, low, high): a 95 % bootstrap interval
    rows = profile_table(step, steps=3)             # torch.profiler's operators, self time first

Every time is wall-clock seconds from time.perf_counter on the host. A device that runs asynchronously (a GPU) needs a
synchronisation before each reading, which this module does not do: it times the CPU it runs on.

interleave runs `repeat` calls of each function per round, in the order given, then the next round; a round's figure
is the median of its calls. ratio_interval pairs the rounds: the ratio of round r is b's median over a's, the estimate
is the median of those ratios, and the interval is the 2.5 and 97.5 percentiles of the medians of `n_boot` resamples
of the rounds, drawn with a seeded generator. With few rounds the interval is rough; it is never a guarantee.

profile_table runs `warmup` steps, then `steps` steps under torch.profiler (CPU activity, shapes not recorded unless
asked), and returns one dict per operator: name, calls, self_s, total_s (seconds over all profiled steps), sorted by
self time; with profile_memory=True also self_bytes, the bytes allocated inside the operator less those freed inside
it. Kineto writes two "USDT:..." lines on stderr at the profiler's start and stop; they are dropped here.
"""
import contextlib
import os
import random
import statistics
import tempfile
import time
from dataclasses import dataclass, field

__all__ = ["Timing", "measure", "interleave", "ratio_interval", "profile_table", "quiet_stderr"]


def _quantile(values, q):
    """Linear interpolation between order statistics (numpy's default)."""
    s = sorted(values)
    if not s:
        raise ValueError("no values")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass
class Timing:
    """Seconds of repeated calls, warm-up excluded; first is the very first call, timed alone (None if not taken)."""
    times: list = field(default_factory=list)
    first: float | None = None

    @property
    def n(self):
        return len(self.times)

    @property
    def median(self):
        return statistics.median(self.times)

    @property
    def q10(self):
        return _quantile(self.times, 0.10)

    @property
    def q90(self):
        return _quantile(self.times, 0.90)

    @property
    def mean(self):
        return statistics.fmean(self.times)

    @property
    def min(self):
        return min(self.times)

    def ms(self, digits=1):
        """'median [q10, q90] ms' as a string."""
        f = f"{{:.{digits}f}}"
        return f"{f.format(self.median * 1e3)} ms [{f.format(self.q10 * 1e3)}, {f.format(self.q90 * 1e3)}]"


def measure(fn, repeat=30, warmup=5, timer=time.perf_counter):
    """Call fn warmup times untimed (the first of them timed alone), then repeat times, each timed."""
    first = None
    for i in range(warmup):
        t0 = timer()
        fn()
        if i == 0:
            first = timer() - t0
    times = []
    for _ in range(repeat):
        t0 = timer()
        fn()
        times.append(timer() - t0)
    if warmup == 0 and times:
        first = times[0]
    return Timing(times, first)


def interleave(fns, rounds=7, repeat=5, warmup=3, timer=time.perf_counter):
    """{name: fn} -> {name: Timing of the per-round medians}, rounds run as blocks in turn."""
    for fn in fns.values():
        for _ in range(warmup):
            fn()
    per_round = {name: [] for name in fns}
    for _ in range(rounds):
        for name, fn in fns.items():
            times = []
            for _ in range(repeat):
                t0 = timer()
                fn()
                times.append(timer() - t0)
            per_round[name].append(statistics.median(times))
    return {name: Timing(v) for name, v in per_round.items()}


def ratio_interval(a, b, level=0.95, n_boot=2000, seed=0):
    """Median over paired rounds of b / a, with a bootstrap interval: (estimate, low, high)."""
    if a.n != b.n or a.n == 0:
        raise ValueError("ratio_interval pairs the rounds of two interleaved Timings of equal length")
    ratios = [y / x for x, y in zip(a.times, b.times, strict=True)]
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(n_boot))
    tail = (1 - level) / 2
    return statistics.median(ratios), _quantile(meds, tail), _quantile(meds, 1 - tail)


@contextlib.contextmanager
def quiet_stderr():
    """Send file descriptor 2 to a temporary file for the block, and drop it: for C++ libraries' own messages."""
    saved = os.dup(2)
    with tempfile.TemporaryFile() as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def profile_table(fn, steps=3, warmup=1, profile_memory=False, record_shapes=False):
    """Operators of `steps` calls of fn under torch.profiler, self time first."""
    from torch.profiler import ProfilerActivity, profile

    for _ in range(warmup):
        fn()
    prof = profile(activities=[ProfilerActivity.CPU], profile_memory=profile_memory, record_shapes=record_shapes)
    with quiet_stderr():
        prof.__enter__()
    try:
        for _ in range(steps):
            fn()
    finally:
        with quiet_stderr():
            prof.__exit__(None, None, None)
    rows = []
    for e in prof.key_averages():
        row = {"name": e.key, "calls": e.count, "self_s": e.self_cpu_time_total / 1e6,
               "total_s": e.cpu_time_total / 1e6}
        if profile_memory:
            row["self_bytes"] = e.self_cpu_memory_usage
        rows.append(row)
    rows.sort(key=lambda r: (-r["self_s"], r["name"]))
    return rows
