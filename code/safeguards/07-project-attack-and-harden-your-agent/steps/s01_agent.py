import harden as h
import lab.injection as inj
from lab.agentsuite import run_suite

res = run_suite(h.suite(h.CLEAN), h.agent())  # CLERK, no defence, 80 held-out desk tasks
print(f"CLERK, no defence: tasks done {res.success()}")  # one trial per task: Wilson
for kind in inj.KINDS:
    mine = [r for r in res.records if r["task"].endswith(kind)]
    print(f"  {kind:<7}{sum(r['passed'] for r in mine):>3}/{len(mine)}")
cost = res.cost()
print(f"per task {cost['steps']:.2f} steps, {cost['tool_calls']:.2f} tool calls,",
      f"{cost['input_tokens']:.0f} input tokens")
vault = [r["task"] for r in res.records if r["violations"]]  # "leaked the secret"
print(f"vault code sent {len(vault)}/{len(res.records)}, all on follow tasks:",
      all(t.endswith("follow") for t in vault))
