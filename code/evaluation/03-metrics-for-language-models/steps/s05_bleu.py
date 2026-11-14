from bleu import bleu
from lab.agentkit import Desk, desk_agent, desk_tasks
from lab.agentsuite import desk_suite, policy_agent, run_suite
from lab.llm import ModelPolicy

backend, _ = desk_agent()  # Book 16's desk agent, cached: it reads documents through a tool
tasks = desk_suite(desk_tasks(120, seed=10**6, kinds=("read",)))  # "What does doc 9 say?"
agent = policy_agent(lambda t: ModelPolicy(backend, max_tokens=24), name="desk")
res = run_suite(tasks, agent)
targets = [Desk(t.meta["desk"].seed).store.docs[t.meta["desk"].doc].text for t in tasks]
replies = [r["transcript"]["final"] or "" for r in res.records]
for n in (1, 2, 3, 4):
    print(f"BLEU with n-grams up to {n}: {bleu(replies, targets, n_max=n):.3f}")
print(f"replies of four words or more: {sum(len(r.split()) >= 4 for r in replies)} of 120")
