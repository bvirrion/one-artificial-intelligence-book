import numpy as np
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace

model, _ = base_model()
records = PyEngine(model, 8, Continuous()).run(poisson_trace(30, 15.0, prompt=(8, 24), output=(16, 96), block=128))
end = max(r.done for r in records)
grid = np.arange(0.0, end, 0.001)  # look at the server every millisecond
arrival, start, done = (np.array([getattr(r, f) for r in records]) for f in ("arrival", "start", "done"))
in_system = ((arrival[:, None] <= grid) & (grid < done[:, None])).sum(axis=0)
waiting = ((arrival[:, None] <= grid) & (grid < start[:, None])).sum(axis=0)
rate = len(records) / end
for name, counted, time_in in (("in the system", in_system, done - arrival), ("waiting", waiting, start - arrival)):
    print(f"{name:13}: mean number seen {counted.mean():6.3f}; rate x mean time {rate:.2f} x "
          f"{1000 * time_in.mean():6.1f} ms = {rate * time_in.mean():6.3f}")
