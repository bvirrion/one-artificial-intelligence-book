from lab.agent import run_agent
from lab.llm import ModelPolicy, ToolModelBackend, tool_model_tools
from lab.tools import ToolRegistry
from library import Library, tasks
from loop import loop
from standin import StandIn

policy = ModelPolicy(ToolModelBackend(), max_tokens=20)
tools = ToolRegistry(tool_model_tools())
for task in ("What is 905+117?", "What is the code of moss?", "What is 268+531?"):
    tr = run_agent(policy, tools, task, max_steps=4)
    print(f"{tr.stop:9} " + " | ".join(m["content"] for m in tr.messages))
clumsy, died, right, steps = StandIn(typo=0.2), 0, 0, 0  # one read in five names no record
for task in tasks(200, seed=1):
    try:
        loop(clumsy, ToolRegistry(Library().tools()), task.text)
    except IndexError:
        died += 1
    tr = run_agent(clumsy, ToolRegistry(Library().tools()), task.text)
    right, steps = right + (tr.final == task.answer), steps + len(tr.steps)
print(f"\n{clumsy.describe()}\nthe loop of this chapter dies on {died} of 200 tasks")
print(f"run_agent answers {right} right, in {steps / 200:.2f} steps on average")
