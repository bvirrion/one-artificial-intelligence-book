"""A new file: the same test with rank 3 stuck before its second all-reduce, and no timeout anywhere. The test would
wait for ever; here a limit of 5 seconds stands in for the hours a CI job would wait, and then everything is killed."""
import subprocess
import time

from s05_multi import start

procs = start(4, 29961, stall=True)
began = time.monotonic()
try:
    procs[0].communicate(timeout=5)
except subprocess.TimeoutExpired:
    alive = [r for r, p in enumerate(procs) if p.poll() is None]
    print(f"after {time.monotonic() - began:.0f} s rank 0 is still waiting; ranks alive: {alive}")
finally:
    for p in procs:
        p.kill()
        p.communicate()
print("exit codes after the kill:", [p.returncode for p in procs])
