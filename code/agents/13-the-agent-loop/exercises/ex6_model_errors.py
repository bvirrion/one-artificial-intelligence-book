"""Exercise 6: TOOLMODEL meets an error: the 50 code questions it never trained on (the last
quarter of the table), through run_agent; what comes back, and what it answers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from collections import Counter  # noqa: E402

from lab.agent import run_agent  # noqa: E402
from lab.llm import ModelPolicy, ToolModelBackend, tool_model_tools  # noqa: E402
from lab.tool_env import code_table  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402

policy, tools = ModelPolicy(ToolModelBackend(), max_tokens=20), ToolRegistry(tool_model_tools())
table, outcome, stops, err = code_table(), Counter(), Counter(), 0
for word in sorted(table)[150:]:
    tr = run_agent(policy, tools, f"What is the code of {word}?", max_steps=4)
    errors = sum(not r.ok for s in tr.steps for r in s.results)
    final = tr.final or ""
    outcome["right" if final == table[word] else "an error came back" if errors else
            "another word looked up"] += 1
    stops[tr.stop] += 1
    err += "err" in final
print(f"outcomes {dict(outcome)}\nstops {dict(stops)}\nanswers holding 'err': {err}")
