"""Exercise 1: the agent generator's input:output ratio as its median output changes, against the published
ratios of the chapter's dated box (47:1 for one tool-and-agent trace, about 100:1 in one agent's note)."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s01_traffic.py"), run_name="exercise")
for median in (30, 60, 120, 240, 480):
    st["KINDS"]["agent"]["output"] = (median, 0.6)
    turns = st["sessions"]("agent", 1000)
    ratio = sum(r.prompt for r in turns) / sum(r.output for r in turns)
    print(f"median output {median:3} tokens: {len(turns):6} turns, input:output {ratio:4.0f}:1")
