from lab.agent import message_tokens
from lab.tools import ToolRegistry
from library import Library, tasks
from loop import loop
from standin import StandIn

policy = StandIn(stop=False)  # it never judges that it knows enough
task = tasks(3, seed=1)[2]
print(policy.describe())
for cap in (10, 50, 200):
    messages, why = loop(policy, ToolRegistry(Library().tools()), task.text, cap=cap)
    calls = [m["content"] for m in messages if m["role"] == "tool_call"]
    print(f"cap {cap:3}: {why}, {len(calls):3} calls, "
          f"last prompt {message_tokens(messages):6,} tokens")
print("last six calls: " + " | ".join(calls[-6:]))
