"""Rank 0 estimates rank 2's clock offset from 50 exchanges of timestamps, keeps the exchange with the shortest round
trip, and corrects rank 2's spans by it."""
import torch
from lab.collectives import recv, send
from ranks import run
from s11_skew import violations
from telemetry import offset


def finish(rank, group, tracer):
    spans = {e["args"]["step"]: (e["ts"], e["ts"] + e["dur"]) for e in tracer.events if e["name"] == "all-reduce"}
    stamp, best = torch.zeros(1, dtype=torch.float64), (None, float("inf"))
    for _ in range(50):
        if rank == 0:
            t0 = tracer.clock()
            send(group, 2, stamp)
            t1, t2 = recv(group, 2, torch.zeros(2, dtype=torch.float64)).tolist()
            est, bound = offset(t0, t1, t2, tracer.clock())
            best = min(best, (est, bound), key=lambda b: b[1])
        elif rank == 2:
            recv(group, 0, stamp)
            t1 = tracer.clock()
            send(group, 0, torch.tensor([t1, tracer.clock()], dtype=torch.float64))
    return spans, best


results = run(29940, steps=200, finish=finish, skew={2: 0.020})
est, bound = results[0][1]
print(f"rank 2's clock is ahead by {est * 1000:.3f} ms, give or take {bound * 1000:.3f} ms")
spans = {r: s for r, (s, _) in results.items()}
spans[2] = {step: (a - est * 1e6, b - est * 1e6) for step, (a, b) in spans[2].items()}
print(f"after the correction: {len(violations(spans))} of 200 steps break the rule")
