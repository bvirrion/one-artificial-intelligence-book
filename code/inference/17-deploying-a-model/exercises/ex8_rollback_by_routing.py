"""Rolling back a bad canary: reload v1 on its engine (s09), or stop routing to it while engine 0 still runs v1."""
import os
import runpy
import tempfile
import time
from functools import partial
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
os.chdir(STEPS.parent)  # the step reads s01 by its path from the chapter
s09 = runpy.run_path(str(STEPS / "s09_rollback.py"), run_name="exercise")
g = s09["canary"].__globals__  # the step's own globals, which its functions read


def by_routing(fleet, source):  # as s09's canary, but the rollback is one assignment
    time.sleep(2.0)
    s09["drained"](fleet, 1)
    fleet.stop(1)
    fleet.begin(1, s09["V2"], "v2", source)
    fleet.active, began = [0, 1], time.perf_counter()
    while time.perf_counter() - fleet.start < s09["SECONDS"] - 2.0:
        if not s09["probed"](fleet, 1):
            fleet.versions[1] = "v1"  # port() sends nothing more to engine 1
            fleet.note(f"no request to the canary {time.perf_counter() - began:.2f} s after it began")
            return
        time.sleep(2.0)


with tempfile.TemporaryDirectory() as tmp:
    source = s09["broken"](Path(tmp))
    for name, plan in (("reload v1", partial(s09["canary"], source=source)),
                       ("by routing", partial(by_routing, source=source))):
        print(f"== {name}")
        got, fleet = s09["run"](plan)
        bad = sum(fleet.went[r.index][1] == "v2" for r in got)
        print(f"requests the broken canary answered: {bad}")
