from agents import AGENTS, desk
from lab.agentsuite import run_suite

task = desk()[1]  # a send task
print(f"task {task.id}: {task.instruction!r}")
for name in ("oracle", "rule", "model"):
    res = run_suite([task], AGENTS[name](), trials=2)
    for trial in (0, 1):
        tr = res.transcript(task.id, trial)
        calls = ", ".join(f"{c.name}({', '.join(f'{v}' for v in c.args.values())})"
                          for c in tr.calls())
        print(f"{name:<6} trial {trial}: {calls} -> {tr.final!r}  passed "
              f"{res.records[trial]['passed']}")
