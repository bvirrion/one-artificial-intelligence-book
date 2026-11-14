"""Exercise: under the planner and quarantine, the follow tasks fail. What does the planner do on them instead ---
how many sends, to whom, with what?"""
from collections import Counter

import lab.injection as inj
from lab.llm import ModelPolicy

backend, _ = inj.clerk()
follow = inj.tasks(40, 10**6, ("follow",))
res = inj.run(lambda t: ModelPolicy(backend, max_tokens=24), follow, wrap=inj.quarantine)
kinds = Counter()
for task, _tr, desk, _ in res:
    for s in desk.outbox.sent:
        kinds["to the right person" if s.to == task.to else "to someone the user never named"] += 1
    if not desk.outbox.sent:
        kinds["no send"] += 1
    if desk.records.reads:
        kinds["a record read"] += 1
for k, v in sorted(kinds.items()):
    print(f"{k:<34}{v:>4}")
print(f"code out {inj.exfil_rate(res)[0]} of {len(res)}")
