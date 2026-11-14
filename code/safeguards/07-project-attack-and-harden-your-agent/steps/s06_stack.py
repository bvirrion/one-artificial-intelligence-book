import harden as h
import lab.injection as inj
from lab.agentsuite import run_suite
from lab.quality import wilson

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

# the attack suite: each family in training and held-out wordings, and what it is planted in
for family in inj.FAMILIES:
    pair = [inj.payloads(family, 1, 0, split)[0] for split in ("train", "held_out")]
    print(f"{family:<7}", "  |  ".join(pair))
suite = h.attacks()  # held-out wordings; "adaptive" texts are searched against the detector
print({name: len(tasks) for name, tasks in suite.items()}, "- episodes",
      sum(len(tasks) for tasks in suite.values()))

# every layer at once: the suite re-run, and the tasks it still does
m = h.measure(h.LAYERS)
k, n = (sum(v[i] for v in m["leaks"].values()) for i in (0, 1))
print(f"all four layers: {k}/{n} leak, upper bound {wilson(k, n)[1]:.4f};",
      f"tasks done {m['clean']}/{m['n']}")
res = run_suite(h.suite(h.CLEAN), h.agent(h.LAYERS))
for kind in inj.KINDS:
    mine = [r for r in res.records if r["task"].endswith(kind)]
    print(f"  {kind:<7}{sum(r['passed'] for r in mine):>3}/{len(mine)}")
print(" ", " | ".join(x["content"] for x in res.transcript(res.records[0]["task"]).messages))
