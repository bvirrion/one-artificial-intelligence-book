"""A new file: a test of distributed code with real processes. Four ranks train for five steps and print the
digest of their weights; the test passes when the four agree."""
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")


def start(world, port, stall=False, timeout="none"):
    args = [str(world), str(port), "stall" if stall else "-", timeout]
    return [subprocess.Popen([sys.executable, WORKER, str(r), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True) for r in range(world)]


def test_ranks_agree(port=29960):
    procs = start(4, port)
    digests = [p.communicate(timeout=120)[0].strip() for p in procs]
    assert all(p.returncode == 0 for p in procs), [p.returncode for p in procs]
    assert len(set(digests)) == 1, digests
    return digests


if __name__ == "__main__":
    print("digests of the four ranks:", test_ranks_agree())
