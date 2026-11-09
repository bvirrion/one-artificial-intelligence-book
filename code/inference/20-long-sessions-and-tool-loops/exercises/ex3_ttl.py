"""Exercise 3: the agent sessions' input bill and misses for several times to live, writes priced at 1.25."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s05_slow_tool.py"), run_name="exercise")
turns = st["sessions"]("agent", 1000)
none = sum(r.prompt for r in turns)
for ttl in (30, 60, 300, 900, 1800, 3600):
    rows = st["later"](turns, ttl)
    cost = sum(c for s in st["by_session"](turns) for c, _ in st["bill"](s, ttl))
    print(f"TTL {ttl:5} s: misses {sum(not h for *_, h in rows):5}, input bill {cost / none:6.1%}")
