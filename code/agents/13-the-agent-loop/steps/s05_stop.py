from lab.agent import run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

task = tasks(3, seed=1)[2]
runs = [("answers when done", StandIn(), {}),
        ("never done, max_steps 20", StandIn(stop=False), {"max_steps": 20}),
        ("never done, max_tokens 1500", StandIn(stop=False), {"max_tokens": 1500}),
        ("never done, no_progress 4, max_steps 100", StandIn(stop=False),
         {"no_progress": 4, "max_steps": 100})]
print(f"{'':42}{'stop':>13}{'steps':>7}{'input tokens':>14}  answer")
for name, policy, stops in runs:
    tr = run_agent(policy, ToolRegistry(Library().tools()), task.text, **stops)
    print(f"{name:42}{tr.stop:>13}{len(tr.steps):7}{tr.input_tokens:14,}  {tr.final}")
