"""Exercise 3: the tool's tries, 1, 2, 3 and 5, with replies lost 1 in 5; 1,000 runs of ten
invoices with a key: tool calls that came back an error, and steps a run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from services import Service  # noqa: E402

for tries in (1, 2, 3, 5):
    errors = steps = repeated = sent = 0
    for seed in range(1000):
        service = Service(p_lost=0.2, seed=seed)
        tr = run_agent(Biller(invoices(10, seed)),
                       tools(service, lambda kind, inv, a: f"run-7:{kind}:{inv}", tries=tries),
                       "Bill.", max_steps=200)
        errors += sum(not r.ok for s in tr.steps for r in s.results)
        steps += len(tr.steps)
        repeated += service.duplicates()
        sent += service.n
    print(f"tries {tries}: {errors:5} calls came back an error, {steps / 1000:.1f} steps a run,"
          f" {sent / 1000:.1f} requests, {repeated} repeated")
