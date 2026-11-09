import multiprocessing
import os
import sys

from lab.scaling import C1, GRIDS, GridPoint, flops_per_token, run_point

sys.stdout.reconfigure(line_buffering=True)


def sweep(name):
    """The runs of one budget's grid, each trained once and then read from the cache."""
    return [run_point(p) for p in GRIDS[name]]


print(f"the budget: {C1:.3e} FLOPs, in seconds as each run was timed when it was trained")
print(f"{'model':9s}{'tokens':>11s}{'seconds':>9s}{'GFLOP/s':>9s}{'tokens/s':>10s}")
for r in sweep("budget"):
    rate = flops_per_token(GridPoint(**{**r["point"], "evals": ()})) * r["tokens_seen"] / r["seconds"]
    print(f"{r['name']:9s}{r['tokens_seen']:11,}{r['seconds']:9.1f}{rate / 1e9:9.2f}"
          f"{r['tokens_seen'] / r['seconds']:10,.0f}")


def other_job(stop):
    """Someone else's work on the same core: a loop that never waits."""
    os.sched_setaffinity(0, {0})
    while not stop.is_set():
        pass


def timed(point):
    """The seconds of the training loop alone, trained here again only to be timed."""
    return run_point(point, cache=False)["seconds"]


os.sched_setaffinity(0, {0})  # this process on core 0 alone, then sharing it
point = GridPoint.tier("G3", 2**18)
alone = timed(point)
stop = multiprocessing.Event()
job = multiprocessing.Process(target=other_job, args=(stop,))
job.start()
loaded = timed(point)
stop.set()
job.join()
print(f"G3 on 262,144 tokens: {alone:.1f} s alone, {loaded:.1f} s sharing its core; "
      f"a 30-second budget buys {30 / alone * 2**18:,.0f} tokens alone and {30 / loaded * 2**18:,.0f} loaded")
