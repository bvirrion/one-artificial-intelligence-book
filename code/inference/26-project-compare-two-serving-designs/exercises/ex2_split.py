"""Exercise 2: how evenly each design splits the work, on the main trace and on s11's fleet."""
import hashlib

from common import step

T, F = step("s02_trace"), step("s11_sim_scale")


def spread(trace, where, n):
    work = [0] * n
    for r, k in zip(trace, where, strict=True):
        work[k] += r.prompt + r.output
    return max(work) / (sum(work) / n)


def hashed(session, n):
    return int(hashlib.sha256(str(session).encode()).hexdigest(), 16) % n


for n, trace in ((2, T["TRACE"]), (16, F["D"]["T"]["make"](F["PER_WORKER"] * 16, F["SECONDS"]))):
    rules = {"A, round robin": [i % n for i in range(len(trace))],
             "B, session mod n": [r.session % n for r in trace],
             "B, session hashed": [hashed(r.session, n) for r in trace]}
    sessions = len({r.session for r in trace})
    print(f"{n} engines, {len(trace)} requests, {sessions} sessions: busiest engine's tokens / mean")
    for name, where in rules.items():
        print(f"  {name:18} {spread(trace, where, n):.2f}")
