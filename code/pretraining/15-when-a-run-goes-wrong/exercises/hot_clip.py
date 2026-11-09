"""Exercise 6: a run that is too hot without being broken: four times the peak, with the clip at 1.0 and without it."""
from _step import run

ns = run("s01_harness.py", stop='summary("healthy"')
for name, clip in (("4x peak, clip 1.0", 1.0), ("4x peak, no clip", None)):
    log = ns["run_broken"](name.replace(" ", "_").replace(",", ""), ns["Fault"](lr=lambda step, lr: lr * 4, clip=clip))
    ns["summary"](name, log)
