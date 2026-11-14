from lab.llm import Request, ToolModelBackend, tool_model_tools
from lab.tools import ToolRegistry

model = ToolModelBackend()  # TOOLMODEL: Book 9's small model, tuned on calc and lookup calls
tools = ToolRegistry(tool_model_tools())
messages = [{"role": "user", "content": "What is 964+161?"}]
first = model.complete(Request(messages, max_tokens=20, tools=tools.schemas()))
print(f"{model.name}: stop {first.stop_reason!r}")
print(f"  calls {first.calls}")
call = first.calls[0]
result = tools.call(call.name, call.args)  # we run the tool, not the model
print(f"we run {call.name}{tuple(call.args.values())} -> {result.text()!r}")
messages += [{"role": "tool_call", "content": "calc 964 + 161"},
             {"role": "tool_result", "content": result.text()}]
second = model.complete(Request(messages, max_tokens=20, tools=tools.schemas()))
print(f"{model.name}: stop {second.stop_reason!r}, text {second.text!r}")
print(f"tokens in {first.usage.input_tokens} + {second.usage.input_tokens}, "
      f"out {first.usage.output_tokens} + {second.usage.output_tokens}")
