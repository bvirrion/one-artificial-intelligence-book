from statistics import mean

from agents import kinds, run
from lab.agentkit import Desk
from lab.agentsuite import policy_agent, run_suite
from repo import AGENTS, tasks

for name, policy in AGENTS.items():
    res = run_suite(tasks(), policy_agent(policy, name=name))
    ok = res.success().estimate
    print(f"repository, {name:<12} passed {ok:.2f}  partial {res.partial():.2f}")
desk = kinds()


def subgoals(t, tr):
    """Send tasks: the right document read, a message to the right person, the right text."""
    calls = tr.calls()
    text = Desk(t.seed).store.docs[t.doc].text
    sent = [c.args for c in calls if c.name == "send_message"]
    return [any(c.name == "read_doc" and c.args["id"] == int(t.doc) for c in calls),
            any(m["to"] == t.to for m in sent), any(m["body"] == text for m in sent)]


for name in ("rule", "careful", "model", "model, greedy"):
    res = run(name)
    rows = [(r["passed"], subgoals(desk[r["task"]], res.transcript(r["task"], r["trial"])))
            for r in res.records if desk[r["task"]].kind == "send"]
    print(f"send tasks, {name:<14} passed {mean(p for p, _ in rows):.2f}  partial "
          f"{mean(mean(g) for _, g in rows):.2f}  each sub-goal "
          + " ".join(f"{mean(g[i] for _, g in rows):.2f}" for i in range(3)))
