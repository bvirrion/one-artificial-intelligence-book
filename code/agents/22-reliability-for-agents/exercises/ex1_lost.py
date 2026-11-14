"""Exercise 1: replies lost 1 in 100, 1 in 20 and 1 in 5; 1,000 runs of ten invoices each, without
and with an idempotency key; and the tool calls that gave up after three tries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from services import Service  # noqa: E402

for p in (0.01, 0.05, 0.2):
    out = []
    for keyed in (False, True):
        repeated = gave_up = 0
        for seed in range(1000):
            service = Service(p_lost=p, seed=seed)
            key = (lambda kind, inv, attempt: f"run-7:{kind}:{inv}") if keyed else None
            tr = run_agent(Biller(invoices(10, seed)), tools(service, key), "Bill.", max_steps=80)
            repeated += service.duplicates()
            gave_up += sum(not r.ok for s in tr.steps for r in s.results)
        out.append(f"{'key' if keyed else 'no key'}: {repeated:4} repeated, {gave_up} gave up")
    print(f"lost 1 in {round(1 / p):3}:  " + ";  ".join(out))
