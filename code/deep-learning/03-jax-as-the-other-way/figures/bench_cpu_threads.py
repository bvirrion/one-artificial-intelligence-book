"""How many threads and how much CPU a JAX matrix product takes, under three settings. Used by the dated box.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import csv
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
CHILD = """
import os, sys, time
if sys.argv[1] == "pin":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import jax.numpy as jnp
x = jnp.ones((1500, 1500))
t, w = os.times(), time.perf_counter()
for _ in range(5):
    (x @ x).block_until_ready()
w, u = time.perf_counter() - w, os.times()
print(len(os.listdir("/proc/self/task")), round((u.user - t.user + u.system - t.system) / w, 1))
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    runs = [("no setting", base, "free"), ("OMP_NUM_THREADS=1", {**base, "OMP_NUM_THREADS": "1"}, "free"),
            ("affinity to one core", base, "pin")]
    with (OUT / "measured_cpu_threads.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["setting", "threads", "cpu_over_wall"])
        for name, env, mode in runs:
            cmd = [sys.executable, "-c", CHILD, mode]
            done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            out.writerow([name, *done.stdout.split()])
    (OUT / "measured_cpu_threads.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; {len(os.sched_getaffinity(0))} cores visible\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
