"""Chapter 20's runaway programs, written into the workspace by s05: a loop that never
ends, an allocation of 1 GiB, a parent that starts three sleeping children, and a loop of
forks."""
SPIN = "while True:\n    pass\n"
HOG = "block = bytearray(1024 ** 3)\nprint('allocated 1 GiB')\n"
SPAWN = """import subprocess, sys, time
kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        for _ in range(3)]
open("kids.txt", "w").write(" ".join(str(k.pid) for k in kids))
time.sleep(60)
"""
FORKS = """import os
kids = 0
try:
    for _ in range(20):
        if os.fork() == 0:
            os._exit(0)
        kids += 1
    print("started", kids, "children")
except BlockingIOError as e:
    print("started", kids, "children, then", type(e).__name__)
"""


def alive(pids):
    """How many of the processes still run (a zombie, dead but not reaped, counts as dead)."""
    def running(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().split(") ")[1][0] != "Z"
        except FileNotFoundError:
            return False
    return sum(running(p) for p in pids)
