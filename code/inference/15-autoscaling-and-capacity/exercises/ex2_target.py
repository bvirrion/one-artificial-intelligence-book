"""Exercise 2: the queue scaler of s05 with other targets of requests held per worker."""
import math

import numpy as np
from _sim import load
from lab.servesim import fleet

ns = load("s05_queue_signal.py", "\n\nrun(QueueScaler())")


def scaler(per_worker):
    class Target(ns["Autoscaler"]):
        def target(self, pool, serving):
            return math.ceil(sum(pool[k].load for k in serving) / per_worker)
    return Target()


print("held per worker  late     p99 TTFT (s)  worker-hours")
for per_worker in (8, 12, 16, 20, 24, 28):
    s = scaler(per_worker)
    records = fleet(ns["TRACE"], s, ns["GPU"], ns["MOST"], ns["SLOTS"])
    log = np.array(s.log)
    paid = float(np.sum(np.diff(log[:, 0], append=ns["MINUTES"] * 60) * log[:, 1])) / 3600
    ttft = np.array([r.first - r.arrival for r in records])
    print(f"{per_worker:15} {np.mean(ttft > ns['TTFT_SLO']):6.2%} {np.percentile(ttft, 99):13.3f}"
          f" {paid:13.2f}")
