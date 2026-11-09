"""The weekend problem: an engine's rating. Replays of generated chat traces at six rates, three seeds each, on a
fresh engine every time; the share of requests within the targets with a bootstrap interval, the sustainable
rate, and where a token's time goes. About ten minutes; its digits depend on the machine and its load."""
import numpy as np
from lab.engine_ctl import Engine
from lab.servesim import latency_report
from lab.trace import chat_trace

RATES, SEEDS, SECONDS, MET = (3, 4, 5, 6, 7, 8), (21, 22, 23), 20.0, 0.95
rng = np.random.default_rng(0)
print("== Part I: replays (chat_trace's rate; three seeds pooled)")
print("rate  offered/s  refused  met    95% interval    goodput/s  busy  compute per token")  # goodput: met / 20 s
rated = None
for rate in RATES:
    good, refused, offered, busy, per_token = [], 0, 0, [], []
    for seed in SEEDS:
        trace = chat_trace(SECONDS, rate, seed=seed)
        with Engine() as engine:
            got = engine.replay(trace, timeout=120)
            stats = engine.stats()
        served = [r for r in got if not r.refused]
        r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
        ok = [(r_.first - r_.arrival <= 0.5 and (r_.done - r_.first) / max(1, len(r_.times) - 1) <= 0.020)
              for r_ in served]
        good += ok + [False] * (len(got) - len(served))  # a refusal does not meet the targets
        refused, offered = refused + len(got) - len(served), offered + len(got)
        busy.append(stats["seconds"] / r["span"])
        per_token.append(stats["seconds"] / stats["tokens"])
    good = np.array(good)
    boot = [rng.choice(good, len(good)).mean() for _ in range(2000)]
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"{rate:4}  {offered / len(SEEDS) / SECONDS:9.2f}  {refused:7}  {good.mean():5.1%}  "
          f"[{low:5.1%}, {high:5.1%}]  {good.sum() / len(SEEDS) / SECONDS:9.2f}  {np.mean(busy):4.0%}  "
          f"{1000 * np.mean(per_token):.3f} ms")
    if low >= MET:
        rated = (rate, offered / len(SEEDS) / SECONDS)
print("== Part II: the rating")
print(f"  the highest rate whose interval stays above {MET:.0%}: chat_trace rate {rated[0]}, "
      f"{rated[1]:.2f} requests a second" if rated else "  no rate meets the target")
