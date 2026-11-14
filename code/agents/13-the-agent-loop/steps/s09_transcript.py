import json

from lab.agent import Transcript, run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

task = tasks(3, seed=1)[2]
tr = run_agent(StandIn(typo=0.2), ToolRegistry(Library().tools()), task.text)
print(f"{'step':>4} {'calls':24} {'ok':>5} {'tokens in':>10} {'out':>4}")
for s in tr.steps:
    calls = ", ".join(f"{c.name} {list(c.args.values())[0]}" for c in s.calls) or "-"
    print(f"{s.index + 1:4} {calls:24} {str(all(r.ok for r in s.results)):>5} "
          f"{s.input_tokens:10} {s.output_tokens:4}  {s.answer or ''}".rstrip())
for s in tr.steps:  # the clock aside, so that the JSON is the same on every run
    s.seconds = 0.0
text = tr.to_json()
back = Transcript.from_dict(json.loads(text))
print(f"stop {tr.stop!r}, final {tr.final!r}, {len(tr.messages)} messages, "
      f"{tr.input_tokens:,} tokens in, {tr.output_tokens} out")
print(f"as JSON: {len(text):,} characters; read back equal: {back == tr}")
