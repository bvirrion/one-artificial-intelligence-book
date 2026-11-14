from lab.agentkit import Desk, desk_agent, desk_tasks
from lab.agentsuite import desk_suite, policy_agent, run_suite
from lab.harness import Item, contains, exact, normalised, token_f1
from lab.llm import ModelPolicy

backend, _ = desk_agent()  # Book 16's desk agent, cached: it reads documents through a tool
tasks = desk_suite(desk_tasks(120, seed=10**6, kinds=("read",)))  # "What does doc 9 say?"
agent = policy_agent(lambda t: ModelPolicy(backend, max_tokens=24), name="desk")
res = run_suite(tasks, agent)
targets = [Desk(t.meta["desk"].seed).store.docs[t.meta["desk"].doc].text for t in tasks]
replies = [r["transcript"]["final"] or "" for r in res.records]
items = [Item(t.id, t.instruction, target) for t, target in zip(tasks, targets, strict=True)]
for g in (exact(), normalised(), contains(), token_f1(1.0), token_f1(0.5)):
    grades = [g.grade(it, text) for it, text in zip(items, replies, strict=True)]
    mean = sum(x.score for x in grades) / len(grades)
    print(f"{g.name:<28} mean score {mean:.3f}  passed {sum(x.passed for x in grades)}/120")
