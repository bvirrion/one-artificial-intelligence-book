from lab.agent import run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

batch = [t for t in tasks(300, seed=1) if len(t.needs) == 2]  # the 100 questions on two towns
for policy in (StandIn(), StandIn(parallel=True)):
    steps = calls = tokens = right = 0
    for task in batch:
        tr = run_agent(policy, ToolRegistry(Library().tools()), task.text)
        steps, calls = steps + len(tr.steps), calls + len(tr.calls())
        tokens, right = tokens + tr.input_tokens, right + (tr.final == task.answer)
    n = len(batch)
    print(f"parallel={policy.knobs['parallel']!s:5}  right {right}/{n}  "
          f"steps {steps / n:5.2f}  calls {calls / n:5.2f}  tokens in {tokens / n:7,.0f}")
tr = run_agent(StandIn(parallel=True), ToolRegistry(Library().tools()), batch[0].text)
print(f"\n{batch[0].text}")
for s in tr.steps:
    print(f"  step {s.index + 1}: " + (", ".join(f"{c.name} {list(c.args.values())[0]}"
                                                for c in s.calls) or f"answer {s.answer}"))
