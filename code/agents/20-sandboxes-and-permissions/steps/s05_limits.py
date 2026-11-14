import os
import signal
import subprocess
import sys
import time

from lab.sandbox import PYTHON, Sandbox
from runaway import FORKS, HOG, SPAWN, SPIN, alive
from workspace import WS, make

make()
for name, text in {"spin.py": SPIN, "hog.py": HOG, "spawn.py": SPAWN,
                   "forks.py": FORKS}.items():
    (WS / name).write_text(text)
try:
    subprocess.run([sys.executable, "spin.py"], cwd=WS, timeout=2)
except subprocess.TimeoutExpired:
    print("spin.py, no limit: still running at 2 s, killed by this step's own cap")
r = Sandbox(WS, cpu_s=1, isolate="none").run([PYTHON, "spin.py"])
killer = signal.Signals(-r.code).name
print(f"spin.py, 1 s of CPU: killed by {killer} after {r.seconds:.0f} s")
r = Sandbox(WS, mem_mb=256, isolate="none").run([PYTHON, "hog.py"])
print(f"hog.py, 256 MB of memory: exit {r.code}, {r.stderr.strip().splitlines()[-1]}")
try:
    subprocess.run([sys.executable, "spawn.py"], cwd=WS, timeout=2)
except subprocess.TimeoutExpired:
    time.sleep(0.5)
    pids = [int(p) for p in (WS / "kids.txt").read_text().split()]
    print(f"spawn.py, no limit: killed at 2 s, its children still running: {alive(pids)}")
    for pid in pids:
        os.kill(pid, signal.SIGKILL)  # this step's own cleanup, by pid
r = Sandbox(WS, timeout_s=2, isolate="none").run([PYTHON, "spawn.py"])
time.sleep(0.5)
pids = [int(p) for p in (WS / "kids.txt").read_text().split()]
print(f"spawn.py, in a sandbox: timed out {r.timed_out}, "
      f"children still running: {alive(pids)}")
r = Sandbox(WS, nproc=6, isolate="none").run([PYTHON, "forks.py"])
print(f"forks.py, 6 processes: {r.stdout.strip()}")
r = Sandbox(WS, nproc=6).run([PYTHON, "forks.py"])
print(f"forks.py, 6 processes, with bubblewrap:\n  {r.stderr.strip()}")
