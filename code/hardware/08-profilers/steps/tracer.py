"""A tracer for our own phases, in the Chrome trace event format: each `with span(name)` writes
one complete event ("ph": "X") with its start and duration in microseconds, so that the file
opens in any viewer of that format (chrome://tracing, Perfetto)."""
import contextlib
import json
import os
import threading
import time

EVENTS = []
T0 = time.perf_counter()


@contextlib.contextmanager
def span(name, **args):
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        EVENTS.append({"name": name, "ph": "X", "ts": (start - T0) * 1e6,
                       "dur": (end - start) * 1e6, "pid": os.getpid(),
                       "tid": threading.get_ident(), "args": args})


def save(path):
    with open(path, "w", encoding="utf8") as f:
        json.dump({"traceEvents": EVENTS, "displayTimeUnit": "ms"}, f)
