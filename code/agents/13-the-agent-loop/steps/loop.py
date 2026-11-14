"""The agent loop in twenty lines: a policy, a registry of tools, a cap on the steps."""
from lab.agent import Answer, Reply, call_text


def loop(policy, registry, task, cap=50):
    """Ask the policy for an action until it answers or cap steps have run; return the
    conversation and why it ended."""
    messages = [{"role": "user", "content": task}]
    for _ in range(cap):
        action = policy(messages, registry.schemas())
        if isinstance(action, Reply):  # a model's action, with the tokens it spent
            action = action.action
        if isinstance(action, Answer):
            messages.append({"role": "assistant", "content": action.text})
            return messages, "answer"
        for call in action if isinstance(action, list) else [action]:
            messages.append({"role": "tool_call", "content": call_text(call, registry),
                             "call": {"name": call.name, "args": call.args}})
            out = registry.get(call.name).fn(call.args)  # the tool itself, as it is
            messages.append({"role": "tool_result", "content": str(out)})
    return messages, "cap"
