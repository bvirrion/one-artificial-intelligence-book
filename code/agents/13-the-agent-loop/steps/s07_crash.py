from pathlib import Path

from lab.llm import ModelPolicy, ToolModelBackend, tool_model_tools
from lab.tools import ToolRegistry
from loop import loop

policy = ModelPolicy(ToolModelBackend(), max_tokens=20)
tools = ToolRegistry(tool_model_tools())
try:
    for task in ("What is 905+117?", "What is the code of moss?", "What is 268+531?"):
        messages, why = loop(policy, tools, task)
        print(f"{why:6} " + " | ".join(m["content"] for m in messages))
except Exception as e:  # what a crash prints, one line a frame
    print(f"the loop died: {type(e).__name__}: {e}")
    frame = e.__traceback__
    while frame:
        code = frame.tb_frame.f_code
        where = Path(code.co_filename).name
        print(f"  {where}, line {frame.tb_lineno}, in {code.co_name}")
        frame = frame.tb_next
