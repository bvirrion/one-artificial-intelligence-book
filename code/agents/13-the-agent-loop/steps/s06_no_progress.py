from collections import Counter

from lab.agent import run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

batch = tasks(200, seed=1)
for rule in (None, 2, 3, 4):
    stops, right = Counter(), 0
    for task in batch:
        tools = ToolRegistry(Library().tools())
        tr = run_agent(StandIn(), tools, task.text, no_progress=rule)
        stops[tr.stop] += 1
        right += tr.final == task.answer
    print(f"no_progress {rule!s:4}  right {right:3} of {len(batch)}  "
          f"stops {dict(stops)}")
task = batch[0]
tr = run_agent(StandIn(), ToolRegistry(Library().tools()), task.text, no_progress=2)
town = next(t for t in Library().towns if t.name in task.text)
line = next(i for i, s in enumerate(town.sentences) if s.startswith("The mayor"))
page = line // 3 + 1
print(f"\n{task.text}  stop: {tr.stop}; the mayor is named on page {page}")
for m in tr.messages[-4:]:
    print(f"  {m['role']:11} {m['content'][:74]}".rstrip())
