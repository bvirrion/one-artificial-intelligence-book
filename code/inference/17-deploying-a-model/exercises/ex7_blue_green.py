"""Blue-green: a second pair of engines loads v2 beside v1's, every request switches at once, then v1 stops."""
import runpy
import threading
import time
from pathlib import Path

from lab.engine_ctl import Engine
from lab.loadgen import replay

STEPS = Path(__file__).resolve().parents[1] / "steps"
s05 = runpy.run_path(str(STEPS / "s05_rolling.py"), run_name="exercise")
BLUE, GREEN = (30170, 30172), (30174, 30176)
state = {"ports": BLUE, "went": {}}
log, start = [], time.perf_counter()


def port(i):
    state["went"][i] = "v2" if state["ports"] == GREEN else "v1"
    return state["ports"][i % 2] + 1


def plan(blue):
    time.sleep(6.0)
    time.sleep(s05["LOAD"])  # green loads while blue serves
    green = [Engine(model=s05["V2"], port=p).__enter__() for p in GREEN]
    log.append((time.perf_counter() - start, "green ready, every new request to it"))
    state["ports"] = GREEN
    for e in blue:  # blue drains, then stops
        while (s := e.stats())["running"] + s["waiting"] > 0:
            time.sleep(0.05)
    time.sleep(0.5)
    for e in blue:
        e.__exit__()
    log.append((time.perf_counter() - start, "blue stopped"))
    state["green"] = green


blue = [Engine(model=s05["V1"], port=p).__enter__() for p in BLUE]
start = time.perf_counter()
worker = threading.Thread(target=plan, args=(blue,))
worker.start()
got = replay(s05["trace"](), "127.0.0.1", port, timeout=s05["SECONDS"] + 20)
worker.join()
for e in state["green"]:
    e.__exit__()
for t, what in log:
    print(f"{t:5.1f} s  {what}")
lost = sum(r.refused in ("unreachable", "cut") for r in got)
v2 = sum(state["went"][r.index] == "v2" for r in got)
four = log[1][0] - (log[0][0] - s05["LOAD"])
print(f"{len(got)} requests: lost {lost}; served by v1 {len(got) - v2}, by v2 {v2}; "
      f"four engines held for {four:.1f} s")
