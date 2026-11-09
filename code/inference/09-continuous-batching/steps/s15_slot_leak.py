from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace


class Leaky(PyEngine):
    def release(self, slot, free):
        pass  # the finished request leaves, and its slot is never handed back


model, _ = base_model()
trace = poisson_trace(20, 2.0, prompt=(8, 24), output=(16, 96), block=128)
engine = Leaky(model, 4, Continuous())
try:
    engine.run(trace, timeout=5.0)
except TimeoutError as e:
    print(f"TimeoutError: {e}")
print(f"{len(trace)} requests; {sum(r.done > 0 for r in engine.records)} finished, then every slot was held")
