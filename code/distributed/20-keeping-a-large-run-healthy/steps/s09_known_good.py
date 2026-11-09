"""Real ranks, the fault of s08 again. Before a new checkpoint may displace older ones it is checked: its weights
finite and its validation loss no more than 0.05 above that of the last known-good checkpoint, which carries a GOOD
object holding its loss. Retention keeps the newest two and the newest known good."""
import statistics
import tempfile
import time

from lab import distckpt
from lab.objectstore import LocalObjectStore
from watched import read_log, run, val_loss


def keep_known_good(folder, keep=2, slack=0.05):
    began, root = time.perf_counter(), f"{folder}/ckpt"
    store, steps = LocalObjectStore(root), distckpt.complete_steps(root)
    good = [s for s in steps if store.list(f"step-{s:08d}/GOOD")]
    loss = val_loss(folder, steps[-1])
    if loss == loss and (not good or loss <= float(store.get(f"step-{good[-1]:08d}/GOOD")) + slack):  # not NaN
        store.put(f"step-{steps[-1]:08d}/GOOD", f"{loss:.4f}".encode())
        good.append(steps[-1])
    for step in steps[:-keep]:
        if step != (good or [None])[-1]:
            store.delete(f"step-{step:08d}/COMMIT")  # the marker first, as chapter 12's prune does
            for key in store.list(f"step-{step:08d}/"):
                store.delete(key)
    with open(f"{folder}/checks.txt", "a") as f:
        f.write(f"{steps[-1]} {steps[-1] in good} {time.perf_counter() - began}\n")


with tempfile.TemporaryDirectory() as folder:
    run(29959, folder, steps=300, wrong=(3, 110), retain=keep_known_good)
    checks = [line.split() for line in open(f"{folder}/checks.txt")]
    print("known good:", [int(s) for s, ok, _ in checks if ok == "True"],
          "refused:", [int(s) for s, ok, _ in checks if ok == "False"])
    times = [x["time"] for x in read_log(folder)[0] if x["rank"] == 0]
    print(f"a check took {statistics.median(float(t) for *_, t in checks):.3f} s at the median;",
          f"a step {statistics.median(b - a for a, b in zip(times, times[1:], strict=False)):.3f} s")
    kept = distckpt.complete_steps(f"{folder}/ckpt")
    print("checkpoints kept, with their validation loss:", {s: round(val_loss(folder, s), 2) for s in kept})
