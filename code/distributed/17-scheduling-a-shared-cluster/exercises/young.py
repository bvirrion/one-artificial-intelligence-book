"""Exercise 4: the preemption run of s09 with saves every 15 minutes to 4 hours, and no save on stop."""
from dataclasses import replace
from functools import partial

from lab.schedsim import backfill, priority, simulate, workload

SLOTS, C = 64, 0.05
jobs = [replace(j, priority=int(j.team == "prod")) for j in workload(
    seed=0, n=3000, slots=SLOTS, load=0.9, teams=("prod", "res", "res", "res"))]
for every in (0.25, 0.5, 1.08, 2.0, 4.0):
    saving = [replace(j, every=every, save=C, useful=1 - C / every) if j.team == "res" else j for j in jobs]
    r = simulate(saving, SLOTS, partial(priority, then=backfill), preempt=True)
    saved = sum(r.idle.values())
    print(f"save every {every:4.2f} h: lost {r.lost:5.0f} + saving {saved:5.0f} = {r.lost + saved:5.0f} slot-h; "
          f"{r.ran['res'] / r.stops:4.1f} h between stops; useful {r.utilisation:.1%}")
