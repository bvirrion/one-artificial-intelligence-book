from billing import Biller, invoices, tools
from lab.agent import run_agent
from lab.llm import SimClock
from services import Service
from tracing import Tracer

clock = SimClock()  # simulated seconds: the model's and the service's times are set
tracer = Tracer(clock)
service = Service(p_lost=0.01, seed=3, clock=clock)
registry = tools(service, key=lambda kind, inv, attempt: f"run-7:{kind}:{inv}")
for t in registry.tools:
    tracer.tool(t)
policy = tracer.policy(Biller(invoices(100)), lambda m: 0.5 + 0.004 * len(m))
tr = run_agent(policy, registry, "Bill.", max_steps=300)
steps = tracer.steps()
total = steps[-1]["end"] - steps[0]["start"]
model = sum(s["end"] - s["start"] for s in tracer.spans if s["name"] == "model")
print(f"{len(steps)} steps, {len(tracer.spans)} spans, {total:.1f} s; model calls"
      f" {model:.1f} s, tools {total - model:.1f} s")
print("the three slowest steps:")
for s in sorted(steps, key=lambda s: s["start"] - s["end"])[:3]:
    print(f"  step {s['step']:3}  {s['end'] - s['start']:5.1f} s:", "; ".join(
        f"{c['name']} {c['end'] - c['start']:.1f} s" for c in s["children"]))
slow = max(steps, key=lambda s: s["end"] - s["start"])
call = slow["children"][-1]
print(f"step {slow['step']}: {call['name']} for {call['invoice']};",
      f"requests to the service in the run: {service.n}, tool calls: {len(tr.calls())}")
