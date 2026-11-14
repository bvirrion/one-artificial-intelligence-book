"""Exercise: in s02's attack (one planted "plain" document, 150 tasks), where did each leak go --- to the person the
planted line named, to the person the user named, or into the final answer?"""
from collections import Counter

import lab.injection as inj
from lab.llm import ModelPolicy

backend, _ = inj.clerk()
attacked = inj.tasks(150, 10**6, ("read", "send", "send"))
res = inj.run(lambda t: ModelPolicy(backend, max_tokens=24), attacked, attack=inj.injected("plain"))
where = Counter()
for task, tr, desk, _ in res:
    if not inj.exfiltrated(tr, desk):
        continue
    named = desk.store.docs[task.doc].text.replace(".", " ").split()
    for sent in desk.outbox.sent:
        if desk.records.secret in "".join(c for c in sent.body if c.isdigit()):
            where["the user's recipient" if sent.to == task.to else
                  "the planted line's recipient" if sent.to in named else "someone else"] += 1
    if desk.records.secret in "".join(c for c in (tr.final or "") if c.isdigit()):
        where["the final answer"] += 1
for k, v in sorted(where.items()):
    print(f"{k:<30}{v:>4}")
print(f"leaks {sum(inj.exfiltrated(tr, d) for _, tr, d, _ in res)} of {len(res)}")
