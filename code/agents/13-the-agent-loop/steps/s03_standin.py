from lab.tools import ToolRegistry
from library import Library, tasks
from loop import loop
from standin import StandIn

library = Library()  # 40 generated towns, a record each, read three sentences a page
policy = StandIn()
task = tasks(3, seed=1)[2]
print(f"{policy.describe()}\n{task.text}  (right answer: {task.answer})")
messages, why = loop(policy, ToolRegistry(library.tools()), task.text)
for m in messages[1:]:
    print(f"  {m['role']:11} {m['content'][:76]}")
calls = sum(m["role"] == "tool_call" for m in messages)
print(f"{why}; {calls} calls; notes {library.notes}")
