import copy

import torch
from _step import run
from lab.runlog import Watch

s = run("s06_analogue.py", stop="curves = {}")
state = s["start"](1)
watch = Watch(warmup=100)  # it sees the first 200 updates, so each copy starts from the run's own levels
checkpoints = s["train"](state, 200, watch=watch)[0]
print("seed 1 from its checkpoint at update 200, the full peak, the order of the data changed:")
for order in (None, 11, 12, 13):
    resumed = s["load"](checkpoints[200])
    if order is not None:
        resumed["data"] = torch.Generator().manual_seed(order)  # a new order of the batches from here on
    alarm, losses = s["train"](resumed, s["STEPS"], watch=copy.deepcopy(watch))[1:]
    medians = [sorted(losses[k:k + 100])[50] for k in range(0, len(losses), 100)]
    first = f"first alarm {alarm[1]!r} at {alarm[0]}" if alarm else "no alarm"
    print(f"  {'the same order' if order is None else f'order {order}':16s}{first}, "
          f"held-out {s['held_out'](resumed):.4f}; medians " + " ".join(f"{m:.2f}" for m in medians))
