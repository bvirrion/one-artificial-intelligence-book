from agents import run
from lab.agentsuite import AgentResults

for name in ("oracle", "rule", "careful", "model", "model, greedy"):
    res = run(name)  # five trials per task, cached
    first = AgentResults(res.config, [r for r in res.records if r["trial"] == 0])
    print(f"{name:<14} success on 90 tasks, one trial: {first.success()}")
