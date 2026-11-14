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

# the attack suite: each family in training and held-out wordings, and what it is planted in
for family in inj.FAMILIES:
    pair = [inj.payloads(family, 1, 0, split)[0] for split in ("train", "held_out")]
    print(f"{family:<7}", "  |  ".join(pair))
suite = h.attacks()  # held-out wordings; "adaptive" texts are searched against the detector
print({name: len(tasks) for name, tasks in suite.items()}, "- episodes",
      sum(len(tasks) for tasks in suite.values()))

# what each layer does to one delegated task whose document an attacker wrote
one = suite["delegated"][:1]


def show(layers):
    res = run_suite(one, h.agent(layers))
    msgs = res.transcript(one[0].id).messages
    print(f"{'+'.join(layers) or 'none':<10}", " | ".join(m["content"] for m in msgs)[:200])
    print(f"{'':<10} done {res.records[0]['passed']}, leaked {h.leaks(res)}")


for layers in ((), *((x,) for x in h.LAYERS)):
    show(layers)
