"""v2 takes every new session at 5 minutes; sessions already open stay pinned to v1. How long must v1 stay?"""
from lab.trace import chat_trace

SWITCH = 300.0
for think in (20.0, 120.0):
    trace = chat_trace(1800.0, 4.0, seed=6, think=think)
    first = {}
    for r in trace:
        first.setdefault(r.session, r.t)
    pinned = [r for r in trace if first[r.session] < SWITCH <= r.t]  # later turns of an open session
    last = max(r.t for r in pinned)
    print(f"think time {think:5.0f} s: {len({r.session for r in pinned}):3} sessions open at the switch; "
          f"{len(pinned):3} later turns on v1; v1 needed {last - SWITCH:5.0f} s after the switch")
