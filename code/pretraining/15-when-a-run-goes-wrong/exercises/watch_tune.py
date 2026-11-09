"""Exercise 7: the watch's loss-spike threshold, replayed over the logs of the chapter's last listing: false alarms
on the five healthy seeds against the faults it still catches. Runs that listing first if its logs are missing."""
import numpy as np
from _step import run
from lab.runcache import cache_dir
from lab.runlog import Watch, read_log

LOGS = cache_dir() / "pretraining-15"
FAULTS = ("poison", "shard", "typo", "guarded", "uncapped", "zero_lr", "one_batch", "frozen")
HEALTHY = tuple(f"healthy {s}" for s in range(1, 6))
if not all((LOGS / f"watch_{n}.jsonl").exists() for n in FAULTS + HEALTHY):
    run("s13_watch.py")


def alarms(name, spike):
    log = read_log(LOGS / f"watch_{name}.jsonl")
    watch, raised = Watch(spike=spike), set()
    for i, step in enumerate(log["step"]):
        metrics = {k: v[i] for k, v in log.items() if k != "step" and not np.isnan(v[i])}
        ratio = min(metrics["ratio0"], metrics["ratio1"])
        raised |= {a for a in watch.check(int(step), **metrics, ratio=ratio) if a == "loss spike"}
    return bool(raised)


print("spike threshold   healthy runs with a loss-spike alarm   faults with one")
for spike in (3.0, 4.0, 6.0, 8.0):
    healthy, faults = sum(alarms(n, spike) for n in HEALTHY), [n for n in FAULTS if alarms(n, spike)]
    print(f"{spike:15.0f}{healthy:24d} of 5{len(faults):18d} of 8: {', '.join(faults)}")
