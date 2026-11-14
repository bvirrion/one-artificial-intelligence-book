import tempfile
from pathlib import Path

from billing import Biller, invoices, tools
from lab.agent import run_agent
from runstate import Saving, resume
from services import Service

TODO, KILL = invoices(100), 141  # 200 calls; the process dies inside step 141


class Killed(Exception):
    pass


def kill(call, result, tr):
    if len(tr.steps) + 1 == KILL:
        raise Killed  # after the tool's effect, before the next state is saved


def key(kind, inv, attempt):
    return f"run-7:{kind}:{inv}"


ref = Service()
done = run_agent(Biller(TODO), tools(ref, key), "Bill.", max_steps=300)
print(f"uninterrupted: {len(done.steps)} steps, {len(ref.effects)} effects")
print(f"killed in step {KILL}, after the {TODO[(KILL - 1) // 2][0]} charge went through")
print("resumed            keys  steps redone  effects repeated  effects unlike the "
      "uninterrupted")
for how in ("from nothing", "from the state", "state, no rng"):
    for keys in (False, True):
        service = Service(keys=keys)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            try:
                run_agent(Saving(Biller(TODO), path, "run-7"), tools(service, key), "Bill.",
                          max_steps=300, after_result=kill)
            except Killed:
                pass
            biller = (Biller(TODO) if how == "from nothing"
                      else resume(path, TODO, 0, rng=how == "from the state")[0])
            note = f"Bill. {biller.done} of {len(biller.plan)} calls were done."
            rest = run_agent(biller, tools(service, key), note, max_steps=300)
        redone = KILL + len(rest.steps) - len(done.steps)  # the killed step counts
        unlike = len(set(ref.effects) - set(service.effects))
        print(f"{how:18} {'yes' if keys else 'no':4} {redone:>12} {service.duplicates():>17}"
              f" {unlike:>32}")
