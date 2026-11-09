import numpy as np
from _step import run
from lab.runlog import Watch

s = run("s06_analogue.py", stop="curves = {}")


class Record:
    """Stands in for a watch: keeps every update's loss and norm, raises nothing."""

    def __init__(self):
        self.seen = []

    def check(self, step, **m):
        self.seen.append((step, m["loss"], m["norm"]))
        return []


runs = {}
for name, peak in (("failing, peak 0.128", s["PEAK"]), ("healthy, peak 0.008", 0.008)):
    record = Record()
    s["train"](s["start"](1), s["STEPS"], peak=peak, watch=record)
    runs[name] = record.seen
for name, seen in runs.items():  # the largest jump each rule sees after the watch's warmup
    norms, loss = [x[2] for x in seen], [x[1] for x in seen]
    jumps = [norms[k] / np.median(norms[k - 100:k]) for k in range(100, len(seen))]
    devs = [(loss[k] - np.median(loss[k - 100:k])) / (1.4826 * np.median(np.abs(
        np.array(loss[k - 100:k]) - np.median(loss[k - 100:k])))) for k in range(100, len(seen))]
    print(f"{name}: largest norm over its median {max(jumps):.1f} at {100 + int(np.argmax(jumps))}, "
          f"largest loss deviation {max(devs):.1f} at {100 + int(np.argmax(devs))}")
losses = [x[1] for x in runs["failing, peak 0.128"]]
rolling = [np.median(losses[max(0, k - 99):k + 1]) for k in range(len(losses))]
rise = next(k for k in range(100, len(losses)) if rolling[k] > min(rolling[:k]) + 0.1)
print(f"the failing run's median of 100 first rises 0.1 above its lowest at update {rise}")
print(f"{'norm x':>7s}{'loss dev':>9s}  {'failing: first alarm':24s}{'first loss spike':>18s}{'healthy alarms':>16s}")
for jump in (2, 3, 4, 6, 10):
    for spike in (4, 6, 8, 12):
        first, loss_first, alarmed = None, None, 0
        for name, seen in runs.items():
            w = Watch(warmup=100, spike=spike, jump=jump)
            for step, loss, norm in seen:
                raised = w.check(step, loss=loss, norm=norm)
                if name.startswith("failing") and raised:
                    first = first or (step, raised[0])
                    loss_first = loss_first or ("loss spike" in raised and step)
                alarmed += bool(name.startswith("healthy") and raised)
        print(f"{jump:7d}{spike:9d}  {f'{first[1]} at {first[0]}' if first else 'none':24s}"
              f"{loss_first or 'none':>18}{alarmed:16d}")
