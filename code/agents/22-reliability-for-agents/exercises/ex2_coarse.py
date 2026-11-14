"""Exercise 2: a key too coarse, the run and the kind but not the invoice; with the service's
check of the arguments, and with a service that answers a known key without looking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from services import Service  # noqa: E402


class NoCheck(Service):
    def request(self, kind, who, what, key=None):
        if key in self.saved:
            return self.saved[key][1]  # the first reply, whatever was asked
        return super().request(kind, who, what, key)


for service in (Service(), NoCheck()):
    tr = run_agent(Biller(invoices(3)), tools(service, lambda kind, inv, a: f"run-7:{kind}"),
                   "Bill.", max_steps=12)
    print(type(service).__name__ + ":", f"{len(tr.steps)} steps, stop {tr.stop}")
    print("  step 3:", tr.steps[2].results[0].text())
    print("  effects:", "; ".join(f"{k} {w}" for k, w, _ in service.effects))
