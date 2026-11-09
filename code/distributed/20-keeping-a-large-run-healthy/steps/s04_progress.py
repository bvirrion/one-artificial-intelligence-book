"""Real ranks: rank 2 freezes at step 100 and never answers again. A monitor that waits for every rank's line of a step
waits with it; one that asks how long ago each rank last wrote does not."""
import tempfile
import threading
import time

from watched import finish, read_log, start

LIMIT = 2.0  # seconds without a new line before the alert; a step takes about 0.02 s here


def wait_for_every_rank(folder, step):
    """The naive monitor: compare the ranks at `step` once all four have written it."""
    offset, seen = 0, set()
    while len(seen) < 4:
        new, offset = read_log(folder, offset)
        seen |= {line["rank"] for line in new if line["step"] == step}
        time.sleep(0.05)


def last_lines(folder):
    """The progress rule: return the newest line of every rank once the newest of them all is LIMIT seconds old."""
    offset, last = 0, {}
    while not last or time.time() - max(line["time"] for line in last.values()) < LIMIT:
        new, offset = read_log(folder, offset)
        last.update({line["rank"]: line for line in new})
        time.sleep(0.05)
    return last, time.time()


with tempfile.TemporaryDirectory() as folder:
    handle = start(29951, folder, steps=300, freeze=(2, 100))
    naive = threading.Thread(target=wait_for_every_rank, args=(folder, 100), daemon=True)
    naive.start()
    last, alerted = last_lines(folder)
    naive.join(timeout=5)
    print(f"the naive monitor, 5 s later: {'still waiting for step 100' if naive.is_alive() else 'returned'}")
    newest = max(line["time"] for line in last.values())
    print(f"progress alert {alerted - newest:.2f} s after the last line; last step by rank:",
          {rank: last[rank]["step"] for rank in sorted(last)})
    print("ranks behind:", [r for r in sorted(last) if last[r]["step"] < max(x["step"] for x in last.values())])
    killed = sorted(r for r, out in finish(handle, timeout=0).items() if "killed" in out)
    print("ranks stopped by the launcher:", killed)
