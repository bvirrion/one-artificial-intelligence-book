from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import StaticBatch
from lab.trace import Request

model, _ = base_model()
OUTPUTS = (12, 20, 9, 15, 30, 11, 18, 100)  # eight requests at once, one of them long
trace = [Request(0.0, 16, n) for n in OUTPUTS] + [Request(0.0, 16, 10)]  # and a ninth, at the same moment

engine = PyEngine(model, slots=8, scheduler=StaticBatch())
records = engine.run(trace)
steps, rows = engine.stats["steps"], engine.stats["row_steps"]
print(f"decode steps {steps}; slot-steps {8 * steps}, of which used {rows} ({rows / (8 * steps):.0%})")
for rec in records[:8]:
    waited = sum(t > rec.done for t in records[7].times)
    print(f"request {rec.index}: {rec.output:3} tokens; its slot then idles for {waited:2} steps")
ninth = records[8]
print(f"request 8 starts after {sum(t < ninth.start for t in records[7].times)} of request 7's tokens")
