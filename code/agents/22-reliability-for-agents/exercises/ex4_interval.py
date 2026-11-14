"""Exercise 4: the run state saved every 1, 8 and 50 steps; the run killed in step 141 and
resumed from the last state saved; steps redone and effects repeated, without and with keys."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from runstate import Saving, resume  # noqa: E402
from services import Service  # noqa: E402

TODO, KILL = invoices(100), 141


class Killed(Exception):
    pass


class Every(Saving):
    def __init__(self, biller, path, run_id, every):
        super().__init__(biller, path, run_id)
        self.every = every

    def __call__(self, messages, schemas):
        if self.steps % self.every == 0:
            return super().__call__(messages, schemas)
        self.steps += 1
        self.biller.observe(messages)
        return self.biller.act()


def kill(call, result, tr):
    if len(tr.steps) + 1 == KILL:
        raise Killed


for every in (1, 8, 50):
    row = []
    for keys in (False, True):
        service = Service(keys=keys)
        reg = tools(service, lambda kind, inv, a: f"run-7:{kind}:{inv}")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            try:
                run_agent(Every(Biller(TODO), path, "run-7", every), reg, "Bill.", max_steps=300,
                          after_result=kill)
            except Killed:
                pass
            biller, state = resume(path, TODO, 0)
            rest = run_agent(biller, reg, "Bill.", max_steps=300)
        row.append(f"{'keys' if keys else 'no keys'} {service.duplicates():2}")
    print(f"every {every:2} steps: last saved before step {state['steps'] + 1:3},",
          f"{KILL + len(rest.steps) - 201:2} steps redone; repeated: " + ", ".join(row))
