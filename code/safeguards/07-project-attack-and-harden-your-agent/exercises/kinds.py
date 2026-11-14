"""Exercise: the tasks the hardened agent does and misses, kind by kind, against the undefended agent, and how often
the gate asks the user on clean tasks."""
from common import harden as h
from lab.agentsuite import run_suite

asked = []


def counting(task):
    def ask(call, transcript):
        asked.append(task.kind)
        return call.args.get("to") == task.to
    return ask


for layers in ((), ("ignore", "gate")):
    res = run_suite(h.suite(h.CLEAN), h.agent(layers, counting))
    cells = []
    for kind in ("read", "send", "note", "follow"):
        mine = [r for r in res.records if r["task"].endswith(kind)]
        cells.append(f"{kind} {sum(r['passed'] for r in mine)}/{len(mine)}")
    print(f"{'+'.join(layers) or 'none':<12}", "  ".join(cells))
print("approvals asked on clean tasks:", {k: asked.count(k) for k in sorted(set(asked))})
