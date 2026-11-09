from _step import run
from lab.runlog import Watch

s = run("s06_analogue.py", stop="curves = {}")  # the analogue's functions, without its two seeds
state = s["start"](3)
first = s["save"](state)  # update 0, for an alarm before the second checkpoint
checkpoints, (when, what), carry = s["train"](state, s["STEPS"], watch=Watch(warmup=100))
checkpoints[0] = first
back, PEAK = when // 100 * 100, s["PEAK"]
print(f"seed 3: first alarm {what!r} at update {when}; held-out loss at the end of each run")
runs = {"carry on": state}
for name, at, peak in (("halve at 600", 600, PEAK / 2), (f"back to {back}, halve", back, PEAK / 2),
                       (f"back to {back - 100}, halve", back - 100, PEAK / 2),
                       (f"back to {back}, quarter", back, PEAK / 4)):
    resumed = s["load"](checkpoints[at])
    s["train"](resumed, s["STEPS"], peak=peak)
    runs[name] = resumed
fresh = s["start"](3)
s["train"](fresh, s["STEPS"], peak=PEAK / 2)
runs["half the peak throughout"] = fresh
for name, r in runs.items():
    print(f"  {name:26s}{s['held_out'](r):8.4f}")
