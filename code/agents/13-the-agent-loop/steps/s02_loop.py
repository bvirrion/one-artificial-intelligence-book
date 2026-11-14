from lab.llm import ModelPolicy, ToolModelBackend, tool_model_tools
from lab.tools import ToolRegistry
from loop import loop

policy = ModelPolicy(ToolModelBackend(), max_tokens=20)  # TOOLMODEL as a policy
tools = ToolRegistry(tool_model_tools())
for task in ("What is 347+589?", "What is the code of daily?", "Repeat: plateau"):
    messages, why = loop(policy, tools, task)
    print(f"{why:6} " + " | ".join(m["content"] for m in messages))
