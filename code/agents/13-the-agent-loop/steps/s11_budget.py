from lab.agent import run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

batch = tasks(200, seed=1)
print(f"{StandIn(slip=0.3).describe()}; 200 tasks")
print(f"{'max_steps':>9} {'right':>6} {'tokens in, a task':>18} "
      f"{'tokens a right answer':>22}")
for budget in (4, 6, 8, 10, 12, 16, 20, 30):
    right = tokens = 0
    for task in batch:
        tr = run_agent(StandIn(slip=0.3), ToolRegistry(Library().tools()), task.text,
                       max_steps=budget)
        right, tokens = right + (tr.final == task.answer), tokens + tr.input_tokens
    print(f"{budget:9} {right / len(batch):6.3f} {tokens / len(batch):18,.0f} "
          f"{tokens / max(right, 1):22,.0f}")
